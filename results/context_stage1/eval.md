# Evaluation output

~~~text
Traceback (most recent call last):
  File "context_stage1/eval.py", line 15, in <module>
    from run import ARMS, OUT, TASKS, lock
  File "context_stage1/run.py", line 18, in <module>
    from run import build_neighbors, get_order_meta
ImportError: cannot import name 'build_neighbors' from partially initialized module 'run' (most likely due to a circular import) (context_stage1/run.py)
~~~
