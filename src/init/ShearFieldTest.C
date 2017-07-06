#include "GlobalVariables.h"
#include "FDM/Inego.h"
#include "init/ShearFieldTest.h"

// Shear Field Test
void ShearFieldTest(const int NX, const int NY, const int NZ, Yarn::ScalarFieldType F) {

   const double rd=0.15, xcd=0.0, ycd=0.25;
   const int NP=NX*NY*NZ;
   double *Fa=new double[NP];
   Pique<double> Fq(Fa, NX, NY, NZ);

   for(int k=0; k<NZ; k++){
    for(int j=0; j<NY; j++){
     for(int i=0; i<NX; i++){
      double x1=grid.x(cartcomm.x.rank()*NX+i);
      double y1=grid.y(cartcomm.y.rank()*NY+j);
      double xo=x1-xcd, yo=y1-ycd;
      Fq(i,j,k)=sqrt(xo*xo+yo*yo)-rd;
     }
    }
   }

   Yarn::FortranArrayToScalarField(NP,Fa,F);
   delete[] Fa;

}

// Shear Field Test
void ShearFieldTestVelocity(const int NX, const int NY, const int NZ, Yarn::VectorFieldType Vel) {
   const double PI=2*acos(0.0);
   // const double period=8.0;
   // const double rd=0.15, xcd=0.0, ycd=0.25;
   const int NP=NX*NY*NZ;
   double *V = new double [NP*3];
   Pique<double> Vq(V,NX,NY,NZ,3);

   for(int k=0; k<NZ; k++){
    for(int j=0; j<NY; j++){
     for(int i=0; i<NX; i++){

      double x1=grid.x(cartcomm.x.rank()*NX+i);
      double y1=grid.y(cartcomm.y.rank()*NY+j);
      //double xo=x1-xcd, yo=y1-ycd;

      double CPIX=cos(PI*(x1+0.5));
      double SPIX=sin(PI*(x1+0.5));
      double CPIY=cos(PI*(y1+0.5));
      double SPIY=sin(PI*(y1+0.5));
      // double CPIT=cos(PI*simtime/period);

      Vq(i,j,k,0)= - ( 2*SPIX*SPIX*SPIY*CPIY); //  *CPIT);
      Vq(i,j,k,1)=   ( 2*SPIX*CPIX*SPIY*SPIY); //  *CPIT);
      Vq(i,j,k,2)= 0.0;

     }
    }
   }

   Yarn::FortranArrayToVectorField(NP,3,V,Vel);
   delete[] V;
}

