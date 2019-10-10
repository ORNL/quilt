#include "Sphere.h"
#include "GlobalVariables.h"
#include "FDM/Inego.h"

void initSphere(const size_t NP, const int NX, const int NY, const int NZ, Yarn::ScalarFieldType F) {
  double xl=(grid.x(cartcomm.x.size()*NX-1)-grid.x(0));
  // Center is at origin. Radius is 4/10th the X-domain length.
  double rc=0.4 *xl;
  initSphere(NP, NX, NY, NZ, F, rc);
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

void initSphere(const size_t NP, const int NX, const int NY, const int NZ, Yarn::ScalarFieldType F, double rc, int nsp_per_dir) {
  assert(NP==NX*NY*NZ);
  const double max_diam = (grid.x(cartcomm.x.size()*NX-1)-grid.x(0))/( (double) nsp_per_dir) ;
 
  double *Fa=new double[NP];
  Pique<double> Fq(Fa, NX, NY, NZ);

  double xc = grid.x(0)+0.5*max_diam;
  for(int ispx=0; ispx<nsp_per_dir; ispx++) {

  double yc = grid.y(0)+0.5*max_diam;
  for(int ispy=0; ispy<nsp_per_dir; ispy++) {

  double zc = grid.z(0)+0.5*max_diam;
  for(int ispz=0; ispz<nsp_per_dir; ispz++) {

  for(int k=0; k<NZ; k++){
    for(int j=0; j<NY; j++){
      for(int i=0; i<NX; i++){
        double x1=grid.x(cartcomm.x.rank()*NX+i)-xc;
        double y1=grid.y(cartcomm.y.rank()*NY+j)-yc;
        double z1=grid.z(cartcomm.z.rank()*NZ+k)-zc;
        double r1=sqrt(x1*x1+y1*y1+z1*z1)-rc;
        if(ispx+ispy+ispz==0) 
          Fq(i,j,k)=r1;
        else
          Fq(i,j,k)=std::fmin(Fq(i,j,k),r1);
      }
    }
  } 

  zc+= max_diam;
  }

  yc+= max_diam;
  }

  xc+= max_diam;
  }

  Yarn::FortranArrayToScalarField(NX*NY*NZ, Fa, F);
  delete[] Fa;
}

void initSphere(const size_t NP, const int NX, const int NY, const int NZ, Yarn::ScalarFieldType F, double loc[3], double rc) {
  assert(NP==NX*NY*NZ);

  double *Fa=new double[NP];
  Pique<double> Fq(Fa, NX, NY, NZ);

  for(int k=0; k<NZ; k++){
    for(int j=0; j<NY; j++){
      for(int i=0; i<NX; i++){
        double x1=grid.x(cartcomm.x.rank()*NX+i)-loc[0];
        double y1=grid.y(cartcomm.y.rank()*NY+j)-loc[1];
        double z1=grid.z(cartcomm.z.rank()*NZ+k)-loc[2];
        double r1=sqrt(x1*x1+y1*y1+z1*z1)-rc;
        Fq(i,j,k)=r1;
      }
    }
  }
  Yarn::FortranArrayToScalarField(NX*NY*NZ, Fa, F);
  delete[] Fa;
}
