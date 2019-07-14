#include "Ellipse.h"
#include "FDM/Pique.h"
#include "GlobalVariables.h"

void initEllipse(const size_t NP, const int NX, const int NY, const int NZ, 
                 Yarn::ScalarFieldType F, 
                 double lc[3], 
                 double major_ax, double minor_ax) {
  assert(NP==NX*NY*NZ);

  double *Fa=new double[NP];
  Pique<double> Fq(Fa, NX, NY, NZ);

  double xc=lc[0];
  double yc=lc[1];
  double zc=lc[2];

  for(int k=0; k<NZ; k++){
    for(int j=0; j<NY; j++){
      for(int i=0; i<NX; i++){
        double ax=major_ax, ay=minor_ax;
        double x =grid.x(cartcomm.x.rank()*NX+i);
        double y =grid.y(cartcomm.y.rank()*NY+j);
        double z =grid.z(cartcomm.z.rank()*NZ+k);
        double xp=(x-xc)/ax;
        double yp=(y-yc)/ay;
        Fq(i,j,k)=sqrt(xp*xp+yp*yp)-1.0;
      }
    }
  }
  Yarn::FortranArrayToScalarField(NX*NY*NZ, Fa, F);
  delete[] Fa;
}
