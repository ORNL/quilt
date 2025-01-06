#include <chrono>
#include "boost/mpi.hpp"
#include "boost/mpi/collectives.hpp"
#include <boost/property_tree/ptree.hpp>
#include <boost/property_tree/xml_parser.hpp>
#include "GlobalVariables.h"
#include "FDM/Yarn.h"
#include "FDM/Corduroy.h"
#include "FDM/Denim.h"
#include "RunParams.h"
#include "Utils.h"
#include "IO/CollectiveSingleFile.h"
#include "FDM/Flannel.h"

#if defined(__CUDACC__) || defined(__HIPCC__)
  #include <thrust/tuple.h>
  namespace TUP=thrust;
#else
  #include <tuple>
  namespace TUP=std;
#endif

namespace pt = boost::property_tree;
typedef Yarn::ScalarFieldType ScalarFieldType;
typedef Yarn::VectorFieldType VectorFieldType;

const int NX=8, NY=8, NZ=8;
size_t NP=NX*NY*NZ;
const int NV=3;
const double pi = 4.0*atan(1.0);
const double L = 1.0;

Corduroy cartcomm;
RunParams param;
boost::mpi::communicator globalcomm;
Greige grid;

// Velocity: u_j = A_j * product( cos(2*pi*m_ij* x_j/L) )
const double m[3][3] = { {1.0, 1.0, 1.0},
                         {1.0, 1.0, 1.0},
                         {1.0, 1.0, 1.0} };
const double A[3] = {1.e-2, 1.e-2, 1.e-2} ;

void initVelocity(VectorFieldType V) {
  double *Fa=new double[NX*NY*NZ*NV];
  Pique<double> Fq(Fa, NX, NY, NZ, NV);

  for(int p=0; p<NV; p++){
    for(int k=0; k<NZ; k++){
      for(int j=0; j<NY; j++){
        for(int i=0; i<NX; i++){
          // Velocity defined on faces. Greige returns localtion of P nodes.
          // Momentum nodes need to be displaced by 0.5*grid_space.
          double x1=grid.x(cartcomm.x.rank()*NX+i)+ (p==0 ? 0.5*param.getfloat("delx") : 0.0);
          double y1=grid.y(cartcomm.y.rank()*NY+j)+ (p==1 ? 0.5*param.getfloat("dely") : 0.0);
          double z1=grid.z(cartcomm.z.rank()*NZ+k)+ (p==2 ? 0.5*param.getfloat("delz") : 0.0);
          Fq(i,j,k,p) = cos(2.0*pi*m[p][0]*x1/L)*
                        cos(2.0*pi*m[p][1]*y1/L)*
                        cos(2.0*pi*m[p][2]*z1/L)*
                        A[p] ;
        }
      }
    }
  }
  Yarn::FortranArrayToVectorField(NX*NY*NZ,NV, Fa, V);
  delete[] Fa;
}

// Bauxite returns rhs -d/dx_j (u_i u_j)
// Analytically, this term is separated into 
// dilatation -u_j *du_i/dx_i
// and gradient -u_i *du_j/dx_i

void initAnalyticalGrad(VectorFieldType G, const int dir) {
  double *Fa=new double[NX*NY*NZ*NV];
  Pique<double> Fq(Fa, NX, NY, NZ, NV);

  for(int k=0; k<NZ; k++){
    for(int j=0; j<NY; j++){
      for(int i=0; i<NX; i++){
        double x1=grid.x(cartcomm.x.rank()*NX+i)+ (dir==0 ? 0.5*param.getfloat("delx") : 0.0);
        double y1=grid.y(cartcomm.y.rank()*NY+j)+ (dir==1 ? 0.5*param.getfloat("dely") : 0.0);
        double z1=grid.z(cartcomm.z.rank()*NZ+k)+ (dir==2 ? 0.5*param.getfloat("delz") : 0.0);
        for(int p=0; p<NV; p++)
          Fq(i,j,k,p) = ( p==0 ? (-2.0*pi*m[dir][0]/L)*sin(2.0*pi*m[dir][0]*x1/L) : cos(2.0*pi*m[dir][0]*x1/L) )
                      * ( p==1 ? (-2.0*pi*m[dir][1]/L)*sin(2.0*pi*m[dir][1]*y1/L) : cos(2.0*pi*m[dir][1]*y1/L) )
                      * ( p==2 ? (-2.0*pi*m[dir][2]/L)*sin(2.0*pi*m[dir][2]*z1/L) : cos(2.0*pi*m[dir][2]*z1/L) )
                      * A[dir] ;
      }
    }
  }
  Yarn::FortranArrayToVectorField(NX*NY*NZ, NV, Fa, G);
  delete[] Fa;
}

void initDilatation(ScalarFieldType G, const int dir) {
  double *Fa=new double[NX*NY*NZ];
  Pique<double> Fq(Fa, NX, NY, NZ);

  for(int k=0; k<NZ; k++){
    for(int j=0; j<NY; j++){
      for(int i=0; i<NX; i++){
        double x1=grid.x(cartcomm.x.rank()*NX+i)+ (dir==0 ? 0.5*param.getfloat("delx") : 0.0);
        double y1=grid.y(cartcomm.y.rank()*NY+j)+ (dir==1 ? 0.5*param.getfloat("dely") : 0.0);
        double z1=grid.z(cartcomm.z.rank()*NZ+k)+ (dir==2 ? 0.5*param.getfloat("delz") : 0.0);
        Fq(i,j,k)=0.0;
        for(int p=0; p<NV; p++)
          Fq(i,j,k) += ( p==0 ? (-2.0*pi*m[p][0]/L)*sin(2.0*pi*m[p][0]*x1/L) : cos(2.0*pi*m[p][0]*x1/L) )
                     * ( p==1 ? (-2.0*pi*m[p][1]/L)*sin(2.0*pi*m[p][1]*y1/L) : cos(2.0*pi*m[p][1]*y1/L) )
                     * ( p==2 ? (-2.0*pi*m[p][2]/L)*sin(2.0*pi*m[p][2]*z1/L) : cos(2.0*pi*m[p][2]*z1/L) )
                     * A[p] ;
      }
    }
  }
  Yarn::FortranArrayToScalarField(NX*NY*NZ, Fa, G);
  delete[] Fa;
}

/* ---------------------------------------------------------------------- */
int main(int argc, char *argv[]){
  boost::mpi::environment env(argc, argv);
  Kokkos::ScopeGuard KokkosScopeGuard;

  // Params
  param.set("periodic_x", "true");
  param.set("periodic_y", "true");
  param.set("periodic_z", "true");
  param.set("px", "2");
  param.set("py", "2");
  param.set("pz", "2");

  int px=param.getint("px");
  int py=param.getint("py");
  int pz=param.getint("pz");
  cartcomm=Corduroy(globalcomm, px, py, pz);

  const double h = L/px/NX;
  param.set("delx", std::to_string(h));
  param.set("dely", std::to_string(h));
  param.set("delz", std::to_string(h));

  double delx=param.getfloat("delx");
  double dely=param.getfloat("dely");
  double delz=param.getfloat("delz");
  grid=Greige(0.5*delx, 0.5*dely, 0.5*delz, delx, dely, delz);

  Yarn::VectorFieldType Analyticalrhs ("Analytical_adv_term", NP, 3);
  Yarn::VectorFieldType rhs ("rhs", NP, 3);
  ScalarFieldType F("F", NP);
  Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
    F(n)=1e12;
    for(int p=0; p<3; p++) rhs(n,p) = 0.0;
  } );

  Kokkos::View<double**> UVW ("StaggeredVelocity", NP, 3);
  initVelocity(UVW);

  for(int dir=0; dir<3; dir++) {
    VectorFieldType G("G", NP, 3);
    initAnalyticalGrad(G,dir);
    ScalarFieldType D("D", NP);
    initDilatation(D,dir);
    Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
      Analyticalrhs(n,dir) = UVW(n,dir)*D(n);
      for(int p=0; p<3; p++)
        Analyticalrhs(n,dir)+= UVW(n,p)*G(n,p);
      Analyticalrhs(n,dir)*=-1.0; // Advection term taken on rhs
    } );
  }

  Bauxite<NX,NY,NZ>::add_advection_term(F, UVW, rhs);

  double errors[3];
  for(int dir=0; dir<3; dir++) {
    double lerr=0.0;
    Kokkos::parallel_reduce(NP, KOKKOS_LAMBDA(const size_t n, double &lmax) {
        lmax=std::fmax(lmax, std::fabs( Analyticalrhs(n,dir) - rhs(n,dir) ));
    }, Kokkos::Max<double>(lerr) );
    errors[dir] = boost::mpi::all_reduce(globalcomm, lerr, boost::mpi::maximum<double>());
  }

  if(globalcomm.rank()==0) printf("Errors <%8.4e, %8.4e, %8.4e>\n", errors[0], errors[1], errors[2]);
  for (int p=0; p<3; p++) if (errors[p]>1e-2) return 1;
  return 0;
}

/*
Error Analysis
px   error
1    2.4e-4
2    1.2e-4
4    6.0e-5
*/
