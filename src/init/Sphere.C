#include "Sphere.h"
#include "GlobalVariables.h"
#include "FDM/Inego.h"

void initSphere(const size_t NP, const int NX, const int NY, const int NZ, Yarn::ScalarFieldType F) {
  assert(NP==NX*NY*NZ);

  double *Fa=new double[NP];
  Pique<double> Fq(Fa, NX, NY, NZ);

  double xl=(grid.x(cartcomm.x.size()*NX-1)-grid.x(0));
  // Center is at origin. Radius is 4/10th the X-domain length.
  double rc=0.4 *xl;

  for(int k=0; k<NZ; k++){
    for(int j=0; j<NY; j++){
      for(int i=0; i<NX; i++){
        double x1=grid.x(cartcomm.x.rank()*NX+i);
        double y1=grid.y(cartcomm.y.rank()*NY+j);
        double z1=grid.z(cartcomm.z.rank()*NZ+k);
        double r1=sqrt(x1*x1+y1*y1+z1*z1)-rc;
        Fq(i,j,k)=r1;
      }
    }
  }
  Yarn::FortranArrayToScalarField(NX*NY*NZ, Fa, F);
  delete[] Fa;
}

void initSphere(const size_t NP, const int NX, const int NY, const int NZ, Yarn::ScalarFieldType F, double rc) {
  assert(NP==NX*NY*NZ);

  double *Fa=new double[NP];
  Pique<double> Fq(Fa, NX, NY, NZ);

  for(int k=0; k<NZ; k++){
    for(int j=0; j<NY; j++){
      for(int i=0; i<NX; i++){
        double x1=grid.x(cartcomm.x.rank()*NX+i);
        double y1=grid.y(cartcomm.y.rank()*NY+j);
        double z1=grid.z(cartcomm.z.rank()*NZ+k);
        double r1=sqrt(x1*x1+y1*y1+z1*z1)-rc;
        Fq(i,j,k)=r1;
      }
    }
  }
  Yarn::FortranArrayToScalarField(NX*NY*NZ, Fa, F);
  delete[] Fa;
}
