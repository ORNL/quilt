#include "Ellipsoid.h"
#include "FDM/Pique.h"
#include "GlobalVariables.h"

void initEllipsoid(const size_t NP, const int NX, const int NY, const int NZ, Yarn::ScalarFieldType F){
  assert(NP==NX*NY*NZ);

  double *Fa=new double[NP];
  Pique<double> Fq(Fa, NX, NY, NZ);

  double xc=0.5*(grid.x(0)+grid.x(cartcomm.x.size()*NX-1));
  double yc=0.5*(grid.y(0)+grid.y(cartcomm.y.size()*NY-1));
  double zc=0.5*(grid.z(0)+grid.z(cartcomm.z.size()*NZ-1));

  for(int k=0; k<NZ; k++){
    for(int j=0; j<NY; j++){
      for(int i=0; i<NX; i++){
        double ax=sqrt(2.0), ay=sqrt(5.0), az=sqrt(7.0);
        double x =grid.x(cartcomm.x.rank()*NX+i);
        double y =grid.y(cartcomm.y.rank()*NY+j);
        double z =grid.z(cartcomm.z.rank()*NZ+k);
        double xp=(x-xc)/ax;
        double yp=(y-yc)/ay;
        double zp=(z-zc)/az;
        Fq(i,j,k)=xp*xp+yp*yp+zp*zp;
      }
    }
  }
  Yarn::FortranArrayToScalarField(NX*NY*NZ, Fa, F);
  delete[] Fa;
}
