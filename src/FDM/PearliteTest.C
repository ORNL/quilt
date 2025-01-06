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

const int NX=16, NY=16, NZ=16;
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

  for(int dir=0; dir<NV; dir++){
    for(int k=0; k<NZ; k++){
      for(int j=0; j<NY; j++){
        for(int i=0; i<NX; i++){
          // Velocity defined on faces. Greige returns localtion of P nodes.
          // Momentum nodes need to be displaced by 0.5*grid_space.
          double x1=grid.x(cartcomm.x.rank()*NX+i)+ (dir==0 ? 0.5*param.getfloat("delx") : 0.0);
          double y1=grid.y(cartcomm.y.rank()*NY+j)+ (dir==1 ? 0.5*param.getfloat("dely") : 0.0);
          double z1=grid.z(cartcomm.z.rank()*NZ+k)+ (dir==2 ? 0.5*param.getfloat("delz") : 0.0);
          Fq(i,j,k,dir) = cos(2.0*pi*m[dir][0]*x1/L)*
                          cos(2.0*pi*m[dir][1]*y1/L)*
                          cos(2.0*pi*m[dir][2]*z1/L)*
                          A[dir] ;
        }
      }
    }
  }
  Yarn::FortranArrayToVectorField(NX*NY*NZ,NV, Fa, V);
  delete[] Fa;
}

// Pearlite returns rhs 0.5*d/dx_i (mu* du_j/dx_i + du_i/dx_j)
// = mu* ( d^2u_j/dx_idx_i + d^2u_i/dx_idx_j )
// = mu* L(u_j) + G_j(Dilatation)
//     Laplacian + GradDilatation
// Assuming mu = constant.

void initLaplacian(ScalarFieldType G, const int dir) {
  double *Fa=new double[NX*NY*NZ];
  Pique<double> Fq(Fa, NX, NY, NZ);

  for(int k=0; k<NZ; k++){
    for(int j=0; j<NY; j++){
      for(int i=0; i<NX; i++){
        double x1=grid.x(cartcomm.x.rank()*NX+i)+ (dir==0 ? 0.5*param.getfloat("delx") : 0.0);
        double y1=grid.y(cartcomm.y.rank()*NY+j)+ (dir==1 ? 0.5*param.getfloat("dely") : 0.0);
        double z1=grid.z(cartcomm.z.rank()*NZ+k)+ (dir==2 ? 0.5*param.getfloat("delz") : 0.0);
        Fq(i,j,k)=0.0;
        for(int p=0; p<NV; p++) {
          double coeff = (-2.0*pi*m[dir][p]/L)*(-2.0*pi*m[dir][p]/L) ;
          Fq(i,j,k)+= -1.0*coeff* A[dir]* cos(2.0*pi*m[dir][0]*x1/L)*
                                          cos(2.0*pi*m[dir][1]*y1/L)*
                                          cos(2.0*pi*m[dir][2]*z1/L) ;
        }
      }
    }
  }
  Yarn::FortranArrayToScalarField(NX*NY*NZ, Fa, G);
  delete[] Fa;
}

void initGradDilatation(ScalarFieldType G, const int dir) {
  double *Fa=new double[NX*NY*NZ];
  Pique<double> Fq(Fa, NX, NY, NZ);

  for(int k=0; k<NZ; k++){
    for(int j=0; j<NY; j++){
      for(int i=0; i<NX; i++){
        double x1=grid.x(cartcomm.x.rank()*NX+i)+ (dir==0 ? 0.5*param.getfloat("delx") : 0.0);
        double y1=grid.y(cartcomm.y.rank()*NY+j)+ (dir==1 ? 0.5*param.getfloat("dely") : 0.0);
        double z1=grid.z(cartcomm.z.rank()*NZ+k)+ (dir==2 ? 0.5*param.getfloat("delz") : 0.0);
        Fq(i,j,k)=0.0;
        for(int p=0; p<NV; p++) {
          double coeff = (-2.0*pi*m[p][p]/L)*(-2.0*pi*m[p][dir]/L);
          // diagonal term
          if (p==dir) Fq(i,j,k)+= -1.0*coeff* A[p]* cos(2.0*pi*m[p][0]*x1/L)*
                                                    cos(2.0*pi*m[p][1]*y1/L)*
                                                    cos(2.0*pi*m[p][2]*z1/L) ;
          // cross derivative term
          else Fq(i,j,k) += ( (3-p-dir)==0 ? cos(2.0*pi*m[p][0]*x1/L) : sin(2.0*pi*m[p][0]*x1/L) )
                          * ( (3-p-dir)==1 ? cos(2.0*pi*m[p][1]*y1/L) : sin(2.0*pi*m[p][1]*y1/L) )
                          * ( (3-p-dir)==2 ? cos(2.0*pi*m[p][2]*z1/L) : sin(2.0*pi*m[p][2]*z1/L) )
                          * A[p]*coeff;
        }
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
  param.set("mu_N", "1.0");
  param.set("mu_P", "1.0");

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
    ScalarFieldType GL("L", NP);
    initLaplacian(GL,dir);
    ScalarFieldType GD("D", NP);
    initGradDilatation(GD,dir);
    Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
      for(int p=0; p<3; p++) Analyticalrhs(n,dir)= GL(n)+GD(n);
    } );
  }

  Pearlite<NX,NY,NZ>::add_shear_stress(F, UVW, rhs);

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
px  error
1   9.7e-3
2   2.5e-3
4   6.3e-4
*/
