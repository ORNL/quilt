#include "HexCylinders.h"
#include "GlobalVariables.h"
#include "FDM/Inego.h"

void initHexCylinders(const size_t NP, const int NX, const int NY, const int NZ, 
                      Yarn::ScalarFieldType F,
                      double r1, double r2 ) {
  assert(NP==NX*NY*NZ);

  double *Fa=new double[NP];
  Pique<double> Fq(Fa, NX, NY, NZ);

  double yl=(grid.y(cartcomm.y.size()*NY-1)-grid.y(0));
  double rc=0.2 *yl;

  for(int k=0; k<NZ; k++){
    for(int j=0; j<NY; j++){
      for(int i=0; i<NX; i++){
        double x1=grid.x(cartcomm.x.rank()*NX+i);
        double y1=grid.y(cartcomm.y.rank()*NY+j);
        double d1=sqrt(x1*x1+y1*y1)-r2;
        Fq(i,j,k)=d1;

               x1=grid.x(cartcomm.x.rank()*NX+i) - grid.x(0);
               y1=grid.y(cartcomm.y.rank()*NY+j) - grid.y(0);
        double d2=sqrt(x1*x1+y1*y1)-r1;
        Fq(i,j,k)=std::fmin(Fq(i,j,k),d2);

               x1=grid.x(cartcomm.x.rank()*NX+i) - grid.x(cartcomm.x.size()*NX-1);
               y1=grid.y(cartcomm.y.rank()*NY+j) - grid.y(0);
               d2=sqrt(x1*x1+y1*y1)-r1;
        Fq(i,j,k)=std::fmin(Fq(i,j,k),d2);

               x1=grid.x(cartcomm.x.rank()*NX+i) - grid.x(cartcomm.x.size()*NX-1);
               y1=grid.y(cartcomm.y.rank()*NY+j) - grid.y(cartcomm.y.size()*NY-1);
               d2=sqrt(x1*x1+y1*y1)-r1;
        Fq(i,j,k)=std::fmin(Fq(i,j,k),d2);

               x1=grid.x(cartcomm.x.rank()*NX+i) - grid.x(0);
               y1=grid.y(cartcomm.y.rank()*NY+j) - grid.y(cartcomm.y.size()*NY-1);
               d2=sqrt(x1*x1+y1*y1)-r1;
        Fq(i,j,k)=std::fmin(Fq(i,j,k),d2);
      }
    }
  }
  Yarn::FortranArrayToScalarField(NX*NY*NZ, Fa, F);
  delete[] Fa;
}



