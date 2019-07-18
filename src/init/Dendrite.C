#include "Dendrite.h"
#include "GlobalVariables.h"
#include "FDM/Inego.h"

void initDendrite(const int NX, const int NY, const int NZ, Yarn::ScalarFieldType F, 
       double R0, double Rb, double M, double theta0) {

  const size_t NP=NX*NY*NZ;
  double *Fa=new double[NP];
  Pique<double> Fq(Fa, NX, NY, NZ);

  for(int k=0; k<NZ; k++){
    for(int j=0; j<NY; j++){
      for(int i=0; i<NX; i++){
        double x1=grid.x(cartcomm.x.rank()*NX+i);
        double y1=grid.y(cartcomm.y.rank()*NY+j);
        double d=sqrt(x1*x1+y1*y1);
        double theta=atan2(y1,x1);
        double R=R0+Rb*cos(M*(theta+theta0));
        Fq(i,j,k)= d-R;
      }
    }
  }
  Yarn::FortranArrayToScalarField(NX*NY*NZ, Fa, F);
  delete[] Fa;
}
