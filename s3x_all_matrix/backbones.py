"""Backbone constructors. External model implementations are supplied by the user."""
import os
import sys
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

WORKSPACE = Path(os.environ.get('S3X_WORKSPACE', Path(__file__).resolve().parents[2])).expanduser().resolve()
REF_ROOT = WORKSPACE / 'CARAT_experiments/hyper_p1_u2_paper_ablation_3seed_20261129_run1'
ROOT = WORKSPACE / 'CARAT_experiments/mmsa_bert768_u2_20261203_run1'
LDDU_ROOT = WORKSPACE / 'LDDU'
sys.path[:0] = [str(REF_ROOT / 'source_code'), str(LDDU_ROOT)]

class LDDUTaskConfig:
    """Exact LDDU config adapted to CMU-MOSEI aligned 768-d BERT."""
    def __init__(self):
        self.num_classes = 6
        self.aligned = True
        self.max_words = 60
        self.max_frames = 60
        self.max_sequence = 60
        self.max_label = 6
        self.threshold = 0.25
        self.text_dim = 768
        self.video_dim = 35
        self.audio_dim = 74
        self.bert_num_hidden_layers = 3
        self.visual_num_hidden_layers = 3
        self.audio_num_hidden_layers = 3
        self.cross_num_hidden_layers = 3
        self.decoder_num_hidden_layers = 1
        self.hidden_size = 256
        self.latent_size = 128
        self.label_dim = 256
        self.pro_dim = 256
        self.cml = 0.3
        self.kll = 0.0
        self.cdl = 1.0
        self.rel = 0.0
        self.crl = 0.3
        self.final_loss = 1.0
        self.moco_queue = 8192
        self.temperature = 0.07
        self.local_rank = 0

def build_carat_768(aligned: bool, device):
    from main import get_args, build_carat
    cfg_dir = str(REF_ROOT / 'source_code/models/configs')
    cmd = [
        'main.py', '--do_train',
        '--data_path', str(WORKSPACE / 'datasets/CMU-MOSEI/aligned/train_valid_test.pt'),
        '--num_classes', '6',
        '--text_dim', '768', '--video_dim', '35', '--audio_dim', '74',
        '--visual_num_hidden_layers', '4', '--text_num_hidden_layers', '6', '--audio_num_hidden_layers', '4',
        '--binary_threshold', '0.25',
        '--recon_mse_weight', '1.0', '--aug_mse_weight', '1.0', '--beta_mse_weight', '0.0',
        '--lsr_clf_weight', '0.01', '--recon_clf_weight', '0.0', '--aug_clf_weight', '0.1',
        '--shuffle_aug_clf_weight', '0.1', '--total_aug_clf_weight', '1.0', '--cl_weight', '1.0',
        '--text_model', cfg_dir, '--visual_model', cfg_dir, '--audio_model', cfg_dir,
    ]
    if aligned:
        cmd.append('--aligned')
    else:
        cmd.append('--unaligned_mask_same_length')
    prev = sys.argv
    try:
        sys.argv = cmd
        args = get_args()
    finally:
        sys.argv = prev
    model = build_carat(args)
    if model.text.embeddings.word_embeddings.in_features != 768:
        model.text.embeddings.word_embeddings = nn.Linear(768, model.text.embeddings.word_embeddings.out_features)
    return model.to(device), args

def build_lddu_768(aligned: bool, device):
    """Build official LDDU with 768-d BERT text; adds CTC(500->50) for unaligned audio/visual."""
    from src.models.myModels import MyModel

    cfg = LDDUTaskConfig()
    cfg.text_dim = 768
    cfg.aligned = aligned
    prev_cwd = os.getcwd()
    try:
        os.chdir(LDDU_ROOT)
        model = MyModel.from_pretrained(
            'bert-base', 'visual-base', 'audio-base', 'cross-base', 'decoder-base',
            task_config=cfg,
        )
    finally:
        os.chdir(prev_cwd)

    if not aligned:
        from models.until_module import CTCModule
        model.v2t_ctc = CTCModule(cfg.video_dim, 50)
        model.a2t_ctc = CTCModule(cfg.audio_dim, 50)
        orig_get_tva = model.get_text_visual_audio_output

        def unaligned_get_tva(text, text_mask, visual, visual_mask, audio, audio_mask):
            if visual.shape[1] > 60:
                visual, _ = model.v2t_ctc(visual)
            if audio.shape[1] > 60:
                audio, _ = model.a2t_ctc(audio)
            return orig_get_tva(text, text_mask, visual, visual_mask, audio, audio_mask)

        model.get_text_visual_audio_output = unaligned_get_tva

    def clean_crl(common_result, groundTruth_labels, stds_features, samples_index=None):
        var_norm2 = torch.norm(stds_features, p=2, dim=-1).view(-1)
        var_scores = F.softmax(var_norm2, dim=0).clamp_min(1e-8)
        common_scores = F.softmax(common_result.view(-1), dim=0).clamp_min(1e-8)
        kl = F.kl_div(var_scores.log(), common_scores, reduction='batchmean') + \
             F.kl_div(common_scores.log(), var_scores, reduction='batchmean')
        return kl / 2.0

    model.CRLDis = clean_crl
    return model.to(device)

def build_lddu_m3ed(device):
    from src.models.myModels import MyModel
    cfg = LDDUTaskConfig()
    cfg.num_classes = 7
    cfg.max_label = 7
    cfg.text_dim = 768
    cfg.video_dim = 1024
    cfg.audio_dim = 342
    cfg.aligned = True
    cfg.moco_queue = 2048

    prev_cwd = os.getcwd()
    try:
        os.chdir(LDDU_ROOT)
        model = MyModel.from_pretrained(
            'bert-base', 'visual-base', 'audio-base', 'cross-base', 'decoder-base',
            task_config=cfg,
        )
    finally:
        os.chdir(prev_cwd)

    # Fix hardcoded 6-class ModuleLists in LDDU to 7 classes for M3ED
    model.final_classifier = nn.ModuleList([nn.Sequential(
        nn.Linear(cfg.latent_size * 3, cfg.hidden_size // 2),
        nn.Dropout(0.1),
        nn.ReLU(),
        nn.Linear(cfg.hidden_size // 2, 1),
        nn.Sigmoid(),
    ) for _ in range(7)])
    model.var_classifier1 = nn.ModuleList([nn.Sequential(
        nn.Linear(cfg.latent_size * 3, cfg.hidden_size // 2),
        nn.Dropout(0.1),
        nn.ReLU(),
        nn.Linear(cfg.hidden_size // 2, 1),
        nn.Sigmoid(),
    ) for _ in range(7)])

    def clean_crl(common_result, groundTruth_labels, stds_features, samples_index=None):
        var_norm2 = torch.norm(stds_features, p=2, dim=-1).view(-1)
        var_scores = F.softmax(var_norm2, dim=0).clamp_min(1e-8)
        common_scores = F.softmax(common_result.view(-1), dim=0).clamp_min(1e-8)
        kl = F.kl_div(var_scores.log(), common_scores, reduction='batchmean') + \
             F.kl_div(common_scores.log(), var_scores, reduction='batchmean')
        return kl / 2.0

    model.CRLDis = clean_crl
    return model.to(device)
