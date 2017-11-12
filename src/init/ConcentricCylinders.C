#include "ConcentricCylinders.h"
#include "GlobalVariables.h"
#include "FDM/Inego.h"

// Initialize two concentric cylinders in a square domain and compute the distance function at each node.
/* ---------------------------------------------------------------------- */
void initConcentricCylinders
    (const size_t NP, const int NX, const int NY, const int NZ, Yarn::ScalarFieldType F) {
  double xl=(grid.x(cartcomm.x.size()*NX-1)-grid.x(0));
  double yl=(grid.y(cartcomm.y.size()*NY-1)-grid.y(0));
  double zl=(grid.z(cartcomm.z.size()*NZ-1)-grid.z(0));
  initConcentricCylinders(NP, NX, NY, NZ, F, 0.2*std::min(xl,yl));
}

/* ---------------------------------------------------------------------- */
void initConcentricCylinders
    (const size_t NP, const int NX, const int NY, const int NZ, Yarn::ScalarFieldType F, double h) {
  assert(NP==NX*NY*NZ);

  double *Fa=new double[NP]; // Pointer to distance function
  Pique<double> Fq(Fa, NX, NY, NZ); // Fq is the distance function in Fortran notation

  double xl=(grid.x(cartcomm.x.size()*NX-1)-grid.x(0));
  double yl=(grid.y(cartcomm.y.size()*NY-1)-grid.y(0));
  double zl=(grid.z(cartcomm.z.size()*NZ-1)-grid.z(0));

  double rci=0.2*std::min(xl,yl);
  double rco=rci+h;

  for(int k=0; k<NZ; k++){
    for(int j=0; j<NY; j++){
      for(int i=0; i<NX; i++){
        double x1=grid.x(cartcomm.x.rank()*NX+i);
        double y1=grid.y(cartcomm.y.rank()*NY+j);
        double r1=sqrt(x1*x1+y1*y1)-rco; // Distance from outer cylinder
        double r2=sqrt(x1*x1+y1*y1)-rci; // Distance from inner cylinder
        double dist=std::min(std::abs(r1),std::abs(r2));
        Fq(i,j,k)=dist;
        if(r1*r2<0.0) Fq(i,j,k) = -dist;
      }
    }
  }
  Yarn::FortranArrayToScalarField(NX*NY*NZ, Fa, F); // Convert back to C style pointer F and delete Fa
  delete[] Fa;
}

