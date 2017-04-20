#include <math.h>
#include <boost/program_options.hpp>
#include <boost/mpi.hpp>
#include "FDM/Yarn.h"
#include "FDM/Denim.h"
#include "FDM/CentDerv2.h"
#include "FDM/Filter4.h"
#include "FDM/Corduroy.h"
#include "RunParams.h"

const int NX=120, NY=140, NZ=96; // Per MPI rank problem size
const int px=2 , py=2 , pz=2 ; // #ranks in each direction
float mx=1, my=1, mz=1; //No. of full waves across px*NX, py*NY, pz*NZ

const double scalex=1.0/0.6;
const double scaley=1.0/0.7;
const double scalez=1.0/0.4;
const double scale[3]={scalex, scaley, scalez}; 

typedef Tulle<NX,NY,NZ> Grid;
typedef Kokkos::DefaultExecutionSpace::size_type size_type;

namespace po = boost::program_options;
boost::mpi::communicator globalcomm;
Corduroy cartcomm;
RunParams param;

/* ---------------------------------------------------------------------- */
struct initsinewave{
  Grid::FieldVarType f, gx, gy, gz;
  float mx, my, mz;
  int   rx, ry, rz;
  initsinewave(Grid::FieldVarType f_ , Grid::FieldVarType gx_,
               Grid::FieldVarType gy_, Grid::FieldVarType gz_,
               float mx_, float my_, float mz_,
               int   rx_, int   ry_, int   rz_)
             :f(f_), gx(gx_), gy(gy_), gz(gz_),
                     mx(mx_), my(my_), mz(mz_),
                     rx(rx_), ry(ry_), rz(rz_) {};
  KOKKOS_INLINE_FUNCTION
  void operator()(const size_type n) const {
    int k=n/NX/NY;
    int j=(n-k*NX*NY)/NX;
    int i=(n-k*NX*NY)%NX;
    double pi=4.0*atan(1.0); 
    double kx=2.0*pi*mx/(px*NX); 
    double ky=2.0*pi*my/(py*NY); 
    double kz=2.0*pi*mz/(pz*NZ); 
    f (i,j,k)= cos((rx*NX+i)*kx)
             * cos((ry*NY+j)*ky)
             * cos((rz*NZ+k)*kz);
    gx(i,j,k)=-sin((rx*NX+i)*kx)*kx*scalex
             * cos((ry*NY+j)*ky)
             * cos((rz*NZ+k)*kz);
    gy(i,j,k)= cos((rx*NX+i)*kx)
             *-sin((ry*NY+j)*ky)*ky*scaley
             * cos((rz*NZ+k)*kz);
    gz(i,j,k)= cos((rx*NX+i)*kx)
             * cos((ry*NY+j)*ky)
             *-sin((rz*NZ+k)*kz)*kz*scalez;
  }
};

/* ---------------------------------------------------------------------- */
struct calcerror_diff {
  Grid::FieldVarType g1, g2; 
  typedef double value_type;
  //constructor
  calcerror_diff(Grid::FieldVarType g1_, Grid::FieldVarType g2_) : g1(g1_), g2(g2_) {}; 
  KOKKOS_INLINE_FUNCTION
  void operator()(const size_type n, double &maxerr) const {
    int k=n/NX/NY;
    int j=(n-k*NX*NY)/NX;
    int i=(n-k*NX*NY)%NX;
    double err=fabs(g1(i,j,k)-g2(i,j,k)); 
    if(maxerr<err) maxerr=err; 
  }
  KOKKOS_INLINE_FUNCTION
  void init(double & maxerr) const { 
    maxerr=0.0; 
  }
  KOKKOS_INLINE_FUNCTION
  void join(volatile double &maxerr, volatile const double &err) const {
    if(maxerr<err) maxerr=err;
  }
};

/* ---------------------------------------------------------------------- */
struct calcerror {
  Grid::FieldVarType g1; 
  typedef double value_type;
  //constructor
  calcerror(Grid::FieldVarType g1_) : g1(g1_) {}; 
  KOKKOS_INLINE_FUNCTION
  void operator()(const size_type n, double &maxerr) const {
    int k=n/NX/NY;
    int j=(n-k*NX*NY)/NX;
    int i=(n-k*NX*NY)%NX;
    double err=fabs(g1(i,j,k)); 
    if(maxerr<err) maxerr=err; 
  }
  KOKKOS_INLINE_FUNCTION
  void init(double & maxerr) const { 
    maxerr=0.0; 
  }
  KOKKOS_INLINE_FUNCTION
  void join(volatile double &maxerr, volatile const double &err) const {
    if(maxerr<err) maxerr=err;
  }
};

/* ---------------------------------------------------------------------- */
int main(int argc, char *argv[]){

  boost::mpi::environment env(argc, argv);
  double permerr;

  po::options_description desc("Allowed options");
  desc.add_options()
      ("mx", po::value<float>(), "No. of waves in the length px*NX")
      ("my", po::value<float>(), "No. of waves in the length py*NY")
      ("mz", po::value<float>(), "No. of waves in the length pz*NZ")
      ("permerr", po::value<float>(), "Permissible error")
      ;
  
  po::variables_map vm;
  po::store(po::parse_command_line(argc, argv, desc), vm);
  po::notify(vm);
  
  if(vm.count("mx")) mx=vm["mx"].as<float>();
  if(vm.count("my")) my=vm["my"].as<float>();
  if(vm.count("mz")) mz=vm["mz"].as<float>();
  if(vm.count("permerr")) permerr=vm["permerr"].as<float>();

  if(globalcomm.rank()==0){
    std::cout << "Initialized MPI with " << globalcomm.size() << " ranks\n";
    std::cout << "Partitioned to cartesian topology  (" << px << "," << py << "," << pz << ")\n"; 
    std::cout << "Per MPI problem size ("               << NX << "," << NY << "," << NZ << ")\n";
    std::cout << "Number of wavelengths("               << mx << "," << my << "," << mz << ")\n";
    if(std::abs(mx-std::round(mx))>1e-8) std::cout << "The sine wave function is not periodic in x\n";
    if(std::abs(my-std::round(my))>1e-8) std::cout << "The sine wave function is not periodic in y\n";
    if(std::abs(mz-std::round(mz))>1e-8) std::cout << "The sine wave function is not periodic in z\n";
  };
  if(std::abs(mx-std::round(mx))>1e-8) param.set("periodic_x", "false");
  if(std::abs(my-std::round(my))>1e-8) param.set("periodic_y", "false");
  if(std::abs(mz-std::round(mz))>1e-8) param.set("periodic_z", "false");
  cartcomm=Corduroy(globalcomm, px, py, pz); 
  
  Kokkos::initialize();
  
  size_type NG=NX*NY*NZ; 

  Grid::FieldVarType f ("f"); 
  Grid::FieldVarType gx("g"); 
  Grid::FieldVarType gy("g"); 
  Grid::FieldVarType gz("g"); 
  
  int rx=cartcomm.x.rank();
  int ry=cartcomm.y.rank();
  int rz=cartcomm.z.rank();
  Kokkos::parallel_for(NG, initsinewave(f, gx, gy, gz, mx, my, mz, rx, ry, rz));
  
  Yarn::ScalarFieldType f1("f1", NG); 
  Yarn::ScalarFieldType df[3]={ 
          Yarn::ScalarFieldType("df1x", NG), 
          Yarn::ScalarFieldType("df1y", NG), 
          Yarn::ScalarFieldType("df1z", NG) };
  
  Grid::FieldVarType dfx("dfx"); 
  Grid::FieldVarType dfy("dfy"); 
  Grid::FieldVarType dfz("dfz"); 
  
  Kokkos::parallel_for(NG, Grid::unweavefield(f, f1)); 
  
  //Denim<NX,NY,NZ,CentDerv2>::denimx(f1, df[0], scale[0]); 
  //Denim<NX,NY,NZ,CentDerv2>::denimy(f1, df[1], scale[1]); 
  //Denim<NX,NY,NZ,CentDerv2>::denimz(f1, df[2], scale[2]); 
  Denim<NX,NY,NZ,CentDerv2>::denimxyz(f1, df, scale);
  
  Kokkos::parallel_for(NG, Grid::weavefield(dfx, df[0])); 
  Kokkos::parallel_for(NG, Grid::weavefield(dfy, df[1])); 
  Kokkos::parallel_for(NG, Grid::weavefield(dfz, df[2])); 

  
  double maxerrx=0.0; 
  double maxerry=0.0; 
  double maxerrz=0.0; 
  Kokkos::parallel_reduce(NG, calcerror_diff(dfx, gx), maxerrx);
  Kokkos::parallel_reduce(NG, calcerror_diff(dfy, gy), maxerry);
  Kokkos::parallel_reduce(NG, calcerror_diff(dfz, gz), maxerrz);

  maxerrx=boost::mpi::all_reduce(globalcomm, maxerrx, boost::mpi::maximum<double>());
  maxerry=boost::mpi::all_reduce(globalcomm, maxerry, boost::mpi::maximum<double>());
  maxerrz=boost::mpi::all_reduce(globalcomm, maxerrz, boost::mpi::maximum<double>());
  
  if(globalcomm.rank()==0) 
    printf("Denim derivative max error X: %9e Y: %9e Z: %9e\n", maxerrx, maxerry, maxerrz); 
  if(maxerrx>permerr || maxerry>permerr || maxerrz>permerr){
    Kokkos::finalize();
    return(1); 
  }

  // Test Filter
  Denim<NX,NY,NZ,Filter4>::denimxyz(f1, df, scale);

  Kokkos::parallel_for(NG, Grid::weavefield(dfx, df[0]));
  Kokkos::parallel_for(NG, Grid::weavefield(dfy, df[1]));
  Kokkos::parallel_for(NG, Grid::weavefield(dfz, df[2]));

  Kokkos::parallel_reduce(NG, calcerror(dfx), maxerrx);
  Kokkos::parallel_reduce(NG, calcerror(dfy), maxerry);
  Kokkos::parallel_reduce(NG, calcerror(dfz), maxerrz);
  Kokkos::finalize();

  maxerrx=boost::mpi::all_reduce(globalcomm, maxerrx, boost::mpi::maximum<double>());
  maxerry=boost::mpi::all_reduce(globalcomm, maxerry, boost::mpi::maximum<double>());
  maxerrz=boost::mpi::all_reduce(globalcomm, maxerrz, boost::mpi::maximum<double>());

  if(globalcomm.rank()==0)
  printf("Denim filter     max error X: %9e Y: %9e Z: %9e\n", maxerrx, maxerry, maxerrz);
  if(maxerrx>permerr || maxerry>permerr || maxerrz>permerr){
    return(1);
  } else {
    return(0);
  }
}
