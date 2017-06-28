#ifndef INITF_H
#define INITF_H

#include "FDM/Yarn.h"
#include "FDM/Inego.h"
#include "GlobalVariables.h"

#if defined(__CUDACC__)
  #include <thrust/tuple.h>
  namespace TUP=thrust;
#else
  #include <tuple>
  namespace TUP=std;
#endif

class initF {
  private:
    const double PI=2*acos(0.0);
    typedef Yarn::ScalarFieldType ScalarFieldType;
    typedef Yarn::VectorFieldType VectorFieldType;

// Functions needed for slotted disc setup
    double circle(double x, double y, double r, double w) { return r-sqrt(x*x+y*y);                                                       }
    double vline (double x, double y, double r, double w) { return std::fabs(x)-(w/2);                                                    }
    double hline (double x, double y, double r, double w) { return std::fabs(y-r+w);                                                      }
    double tpoint(double x, double y, double r, double w) { return sqrt(vline(x,y,r,w)*vline(x,y,r,w)+hline(x,y,r,w)*hline(x,y,r,w));     }
    double bpoint(double x, double y, double r, double w) { return sqrt(vline(x,y,r,w)*vline(x,y,r,w)+(std::fabs(y)+r)*(std::fabs(y)+r)); }

  public:

// Shear Field Test
    void ShearFieldTest(const int NX, const int NY, const int NZ, ScalarFieldType F) {

    const double rd=0.15, xcd=0.0, ycd=0.25, period=8.0;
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

    };

// Shear Field Test
    void ShearFieldTestVelocity(const int NX, const int NY, const int NZ, VectorFieldType Vel, double simtime) {

    const double rd=0.15, xcd=0.0, ycd=0.25, period=8.0;
    const int NP=NX*NY*NZ;
    double *V = new double [NP*3];
    Pique<double> Vq(V,NX,NY,NZ,3);

    for(int k=0; k<NZ; k++){
     for(int j=0; j<NY; j++){
      for(int i=0; i<NX; i++){

       double x1=grid.x(cartcomm.x.rank()*NX+i);
       double y1=grid.y(cartcomm.y.rank()*NY+j);
       double xo=x1-xcd, yo=y1-ycd;

       double CPIX=cos(PI*(x1+0.5));
       double SPIX=sin(PI*(x1+0.5));
       double CPIY=cos(PI*(y1+0.5));
       double SPIY=sin(PI*(y1+0.5));
       double CPIT=cos(PI*simtime/period);

       Vq(i,j,k,0)= - ( 2*SPIX*SPIX*SPIY*CPIY *CPIT);
       Vq(i,j,k,1)=   ( 2*SPIX*CPIX*SPIY*SPIY *CPIT);
       Vq(i,j,k,2)= 0.0;

      }
     }
    }

    Yarn::FortranArrayToVectorField(NP,3,V,Vel);
    delete[] V;
    };

// Slotted Disc Test
   void SlottedDiscTest(const int NX, const int NY, const int NZ, ScalarFieldType F, VectorFieldType Vel) {
    const double rd=0.15, ws=0.05, xcd=0.0, ycd=0.25;
    const int NP=NX*NY*NZ;

    double *Fa=new double[NP];
    Pique<double> Fq(Fa, NX, NY, NZ);

    double *V = new double [NP*3];
    Pique<double> Vq(V,NX,NY,NZ,3);

    for(int k=0; k<NZ; k++){
     for(int j=0; j<NY; j++){
      for(int i=0; i<NX; i++){
       double x1=grid.x(cartcomm.x.rank()*NX+i);
       double y1=grid.y(cartcomm.y.rank()*NY+j);
       double xo=x1-xcd, yo=y1-ycd;
       double yh=rd-ws; // double yh = 0.0;

       Fq(i,j,k)=-circle(xo,yo,rd,ws);                                                                                                  // Region 5
       if (std::fabs(xo)>=ws/2 && yo<=yh) Fq(i,j,k) = -std::fmin(circle(xo,yo,rd,ws),vline(xo,yo,rd,ws) );                              // Region 1
       if (std::fabs(xo)>=ws/2 && yo> yh) Fq(i,j,k) = -std::fmin(circle(xo,yo,rd,ws),tpoint(xo,yo,rd,ws));                              // Region 2
       if (std::fabs(xo)< ws/2 && yo>=yh) Fq(i,j,k) = -std::fmin(circle(xo,yo,rd,ws),hline(xo,yo,rd,ws) );                              // Region 3
       if (std::fabs(xo)< ws/2 && yo< yh) Fq(i,j,k) = -std::fmin(std::fmin(hline(xo,yo,rd,ws),vline(xo,yo,rd,ws)),bpoint(xo,yo,rd,ws)); // Region 4

       Vq(i,j,k,0)=-2*PI*y1;
       Vq(i,j,k,1)= 2*PI*x1;
       Vq(i,j,k,2)= 0.0;

      }
     }
    }
    Yarn::FortranArrayToScalarField(NP,Fa,F);
    delete[] Fa;

    Yarn::FortranArrayToVectorField(NP,3,V,Vel);
    delete[] V;
  };

// Concentric Cylinders Test
    void ConcentricCylindersTest(const int NX, const int NY, const int NZ, ScalarFieldType F, VectorFieldType Vel) {
    const double rco=15.0, rci=7.0, xcd=0.0, ycd=0.0;
    const int NP=NX*NY*NZ;

    double *Fa=new double[NP];
    Pique<double> Fq(Fa, NX, NY, NZ);

    double *V = new double [NP*3];
    Pique<double> Vq(V,NX,NY,NZ,3);

    for(int k=0; k<NZ; k++){
     for(int j=0; j<NY; j++){
      for(int i=0; i<NX; i++){
       double x1=grid.x(cartcomm.x.rank()*NX+i);
       double y1=grid.y(cartcomm.y.rank()*NY+j);
       double xo=x1-xcd, yo=y1-ycd;

       double r1=sqrt(x1*x1+y1*y1)-rco;
       double r2=sqrt(x1*x1+y1*y1)-rci;
       double dist=std::fmin(std::fabs(r1),std::fabs(r2));
       Fq(i,j,k)=dist;
       if(r1*r2>0.0) Fq(i,j,k) = -dist;

       Vq(i,j,k,0)= 1.0;
       Vq(i,j,k,1)= 2.0;
       Vq(i,j,k,2)= 0.0;
      }
     }
    }
    Yarn::FortranArrayToScalarField(NP,Fa,F);
    delete[] Fa;

    Yarn::FortranArrayToVectorField(NP,3,V,Vel);
    delete[] V;
  };

// Double vortex test
    void DoubleVortexTest(const int NX, const int NY, const int NZ, ScalarFieldType F, VectorFieldType V) {

    const double rd=0.15, xcd=0.0, ycd=0.0;
    const int NP=NX*NY*NZ;

    double *Fa=new double[NP];
    Pique<double> Fq(Fa, NX, NY, NZ);

    double *Va=new double[NP];
    Pique<double> Vq(Va, NX, NY, NZ);

    for(int k=0; k<NZ; k++){
     for(int j=0; j<NY; j++){
      for(int i=0; i<NX; i++){
       double x1=grid.x(cartcomm.x.rank()*NX+i);
       double y1=grid.y(cartcomm.y.rank()*NY+j);
       double xo=x1-xcd, yo=y1-ycd;
       Fq(i,j,k)=sqrt(xo*xo+yo*yo)-rd;

       Vq(i,j,k,0)=1.0;
       Vq(i,j,k,1)=1.0;
       Vq(i,j,k,2)=0.0;
      }
     }
    }

    Yarn::FortranArrayToScalarField(NP,Fa,F);
    delete[] Fa;

//    Yarn::FortranArrayToScalarField(NP,Va,V);
//    delete[] Va;
    };

// Plane
    void Plane(const int NX, const int NY, const int NZ, double normal[3], double P[3], ScalarFieldType F) {

    double n[3];
    double mag_normal=sqrt(normal[0]*normal[0]+normal[1]*normal[1]+normal[2]*normal[2]);
           n[0]=normal[0]/mag_normal;
           n[1]=normal[1]/mag_normal;
           n[2]=normal[2]/mag_normal;

    // Plane defined as (r_vec - P_vec) . n_vec = 0
    // ax + by + cz = d
    double a = n[0];
    double b = n[1];
    double c = n[2];
    double d = P[0]*n[0] + P[1]*n[1] + P[2]*n[2];
    const int NP=NX*NY*NZ;

    double *Fa=new double[NP];
    Pique<double> Fq(Fa, NX, NY, NZ);

    for(int k=0; k<NZ; k++){
     for(int j=0; j<NY; j++){
      for(int i=0; i<NX; i++){
       double x1=grid.x(cartcomm.x.rank()*NX+i);
       double y1=grid.y(cartcomm.y.rank()*NY+j);
       double z1=grid.z(cartcomm.z.rank()*NZ+k);

       double sd = (P[0]-x1)*n[0] + (P[1]-y1)*n[1] + (P[2]-z1)*n[2];
       Fq(i,j,k)=-sd;
      }
     }
    }
    Yarn::FortranArrayToScalarField(NP,Fa,F);
    delete[] Fa;
  };


// Sphere, 3D Vortex Test
    static void VortexTestDistance(const int NX, const int NY, const int NZ, ScalarFieldType F) {
     double xc=-0.15, yc=-0.15, zc=-0.15, rc=0.15;

     size_t NP=NX*NY*NZ;
     double *Fa=new double[NP];
     Pique<double> Fq(Fa, NX, NY, NZ);

     for(int k=0; k<NZ; k++){
      for(int j=0; j<NY; j++){
       for(int i=0; i<NX; i++){
        double x1=grid.x(cartcomm.x.rank()*NX+i)-xc;
        double y1=grid.y(cartcomm.y.rank()*NY+j)-yc;
        double z1=grid.z(cartcomm.z.rank()*NZ+k)-zc;

        double r=sqrt( x1*x1 + y1*y1 + z1*z1 ) - rc;
        Fq(i,j,k)=r;
       }
      }
     }

     Yarn::FortranArrayToScalarField(NP,Fa,F);
     delete[] Fa;

    };

    void VortexTestVelocity(const int NX, const int NY, const int NZ, VectorFieldType V, double simtime=0.0) {
     double period=3.0;

     size_t NP=NX*NY*NZ;
     double *Va=new double[NP*3];
     Pique<double> Vq(Va, NX, NY, NZ, 3);

     for(int k=0; k<NZ; k++){
      for(int j=0; j<NY; j++){
       for(int i=0; i<NX; i++){
        double x1=grid.x(cartcomm.x.rank()*NX+i)+0.5;
        double y1=grid.y(cartcomm.y.rank()*NY+j)+0.5;
        double z1=grid.z(cartcomm.z.rank()*NZ+k)+0.5;

        double CPIX=cos(PI*x1);
        double SPIX=sin(PI*x1);
        double CPIY=cos(PI*y1);
        double SPIY=sin(PI*y1);
        double CPIZ=cos(PI*z1);
        double SPIZ=sin(PI*z1);
        double CPIT=cos(PI*simtime/period);

        Vq(i,j,k,0)= 2* CPIT*   SPIX*SPIX* 2*SPIY*CPIY* 2*SPIZ*CPIZ;
        Vq(i,j,k,1)=   -CPIT* 2*SPIX*CPIX*   SPIY*SPIY* 2*SPIZ*CPIZ;
        Vq(i,j,k,2)=   -CPIT* 2*SPIX*CPIX* 2*SPIY*CPIY*   SPIZ*SPIZ;
       }
      }
     }

     Yarn::FortranArrayToVectorField(NP,3,Va,V);
     delete[] Va;
    };

};

#endif

