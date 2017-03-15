#include "TwoCylinders.h"
#include "GlobalVariables.h"
#include "FDM/Inego.h"

void initTwoCylinders(const size_t NP, const int NX, const int NY, const int NZ, Yarn::ScalarFieldType F) {
  assert(NP==NX*NY*NZ);

  double *Fa=new double[NP];
  Pique<double> Fq(Fa, NX, NY, NZ);

  double xl=(grid.x(cartcomm.x.size()*NX-1)-grid.x(0));
  double yl=(grid.y(cartcomm.y.size()*NY-1)-grid.y(0));
  double zl=(grid.z(cartcomm.z.size()*NZ-1)-grid.z(0));
  // Center is midway between origin and X-boundary. Radius is 1/10th the X-domain length.
  double xc=0.25*xl;
  double yc=0.1 *yl;
  double rc=0.1 *xl;

  for(int k=0; k<NZ; k++){
    for(int j=0; j<NY; j++){
      for(int i=0; i<NX; i++){
        double x1=grid.x(cartcomm.x.rank()*NX+i)-xc;
        double x2=grid.x(cartcomm.x.rank()*NX+i)+xc;
        double y1=grid.y(cartcomm.y.rank()*NY+j)-yc;
        double y2=grid.y(cartcomm.y.rank()*NY+j)+yc;
        double r1=sqrt(x1*x1+y1*y1)-rc;
        Fq(i,j,k)=r1;
        double r2=sqrt(x2*x2+y2*y2)-rc;
        if(r2<Fq(i,j,k)) Fq(i,j,k)=r2;
      }
    }
  }
  Yarn::FortranArrayToScalarField(NX*NY*NZ, Fa, F);
  delete[] Fa;
}
