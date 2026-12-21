#include <vector>
#include <algorithm>
extern "C" void ap(int b,int g,int n,int m,int* W,int* group,int* truth,int* ends,double* out){
#pragma omp parallel for num_threads(4)
 for(int i=0;i<b;i++){
  auto w=W+i*g;
  double total=0;
  for(int j=0;j<m;j++){
   int tp=0,all=0,last=0;
   double cost=0;
   for(int k=n*j;k<n*(j+1);k++){
    int a=w[group[k]]; all+=a; tp+=a*truth[k];
    if(ends[k] && tp>last){cost+=double(tp-last)*tp/all;last=tp;}
   }
   if(tp)total+=cost/tp;
  }
  out[i]=total*100/m;
 }
}
