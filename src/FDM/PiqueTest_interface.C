#include <stdio.h>
#include "Pique.h" 

extern "C" void piquetest_interface_(double* ax, double* by, double* cz, double* dv){
  Pique<double> px(ax, ENDX, ENDY, ENDZ, ENDV, STRX, STRY, STRZ, STRV),
                py(by, ENDX, ENDY, ENDZ, ENDV, STRX, STRY, STRZ, STRV),
                pz(cz, ENDX, ENDY, ENDZ, ENDV, STRX, STRY, STRZ, STRV),
                pv(dv, ENDX, ENDY, ENDZ, ENDV, STRX, STRY, STRZ, STRV);

  for(int i=0; i<1000; i++){
    int mx=STRX+rand()%(ENDX-STRX+1);
    int my=STRY+rand()%(ENDY-STRY+1);
    int mz=STRZ+rand()%(ENDZ-STRZ+1);
    int mv=STRV+rand()%(ENDV-STRV+1);
    double tmpx=px(mx,my,mz,mv);
    double tmpy=py(mx,my,mz,mv);
    double tmpz=pz(mx,my,mz,mv);
    double tmpv=pv(mx,my,mz,mv);
    if(tmpx!=mx || tmpy!=my || tmpz!=mz || tmpv!=mv) {
      printf("error in pique lookup %d %d %d %d %12.5e %12.5e %12.5e %12.5e \n", mx, my, mz, mv, tmpx, tmpy, tmpz, tmpv);
    }
  };
}
