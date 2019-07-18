#include <chrono>
#include <tgmath.h>
#include "boost/mpi.hpp"
#include "boost/mpi/collectives.hpp"
#include "GlobalVariables.h"
#include "FDM/Yarn.h"
#include "FDM/Corduroy.h"
#include "RunParams.h"
#include "Utils.h"
#include "FDM/Ikat.h"
#include "IO/Writer.h"
#include "FDM/Haegher.h"
#include "FDM/Gotham.h"
#include "FDM/Embroid.h"
#include "FDM/Faze.h"
#include "FDM/Lendl.h"
#include "FDM/Fence.h"
#include "analysis/Hedron.h"
#include "init/Dendrite.h"
typedef Yarn::ScalarFieldType ScalarFieldType;
typedef Yarn::VectorFieldType VectorFieldType;

const int NX=64, NY=64, NZ=1;
size_t NP=NX*NY*NZ;

Corduroy cartcomm;
RunParams param;
boost::mpi::communicator globalcomm;
Greige grid;

double simtime=0.0;
double timestepsize;
double last_checkpoint_simtime=0.0;
int current_timestep=0;

/* ---------------------------------------------------------------------- */
int main(int argc, char *argv[]){
  boost::mpi::environment env(argc, argv);
  Kokkos::ScopeGuard KokkosScopeGuard(argc, argv);

  int opt; std::string mechanismfile, inputfile;
  while ((opt = getopt(argc, argv, "i:m:")) != -1) {
    switch (opt) {
    case 'i':
      inputfile=std::string(optarg);
      break;
    default: /* '?' */
      fprintf(stderr, "Usage: %s [-i inputfile] \n", argv[0]);
      //exit(EXIT_FAILURE);
    }
  }
  param=RunParams(globalcomm, inputfile);
  if(globalcomm.rank()==0) param.print();

  int px=param.getint("px"),
      py=param.getint("py"),
      pz=param.getint("pz"); // #ranks in each direction
  double delx = param.getfloat("delx");
  double dely = param.getfloat("dely");
  double delz = param.getfloat("delz");
  timestepsize = param.present("timestepsize") ? param.getfloat("timestepsize") : timestepsize ;
  cartcomm=Corduroy(globalcomm, px, py, pz);
  grid=Greige(-0.5*delx*(NX*px-1), -0.5*dely*(NY*py-1), -0.5*delz*(NZ*pz-1), delx, dely, delz);
  if(globalcomm.rank()==0){
   float dx=param.getfloat("delx")*1e6;
   float dy=param.getfloat("dely")*1e6;
   float dz=param.getfloat("delz")*1e6;
    std::cout << "Run started on " << Utils::now("%c") << std::endl;
    std::cout << "Initialized MPI with " << globalcomm.size() << " ranks\n";
    std::cout << "Per MPI problem size ("               << NX << "," << NY << "," << NZ << ")\n";
    std::cout << "Grid spacing in um   ("               << dx << "," << dy << "," << dz << ") \n";
  }

  /* ---------------------------------------------------------------------- */

// -------------- Begin initialization ---------------------------------------
  double dmax=param.present("reinit_band_num_cells") ? param.getfloat("reinit_band_num_cells")*param.getfloat("delx") : 1e12 ;
  const int xrank=cartcomm.x.rank();
  const int yrank=cartcomm.y.rank();
  const int zrank=cartcomm.z.rank();
  Writer<NX,NY,NZ> output;
  // ------- Generates anisotropy ----------
  FazeProp A(param.getfloat("isotropic_surface_tension"),
             param.getfloat("anisotropy_strength"),
             param.getfloat("mode"),
             param.getfloat("symmetry_angle"));
  // ---------------------------------------
  ScalarFieldType F  ("F"  , NP);
  ScalarFieldType D  ("D"  , NP);
  ScalarFieldType D0 ("D0" , NP);
  ScalarFieldType D2 ("D2" , NP);
  ScalarFieldType T  ("T"  , NP);
  ScalarFieldType S  ("S"  , NP);
  ScalarFieldType TI ("TI" , NP);
  bool rst=param.present("rst") ? param.getbool("rst") : false ;
  if(!rst) {

    // ------------ Get params for initial seed ---------------
    double T_inf   = param.getfloat("T_inf"         );
    double R0      = param.getfloat("initial_radius");
    double Rb      = param.getfloat("seed_amplitude");
    double M       = param.getfloat("seed_mode"     );
    double theta0 = param.getfloat("seed_angle"    );
    // Initialize seed
    initDendrite(NX,NY,NZ, F, R0,Rb,M,theta0);
    output.WriteScalarToFile(F,  "Dendrite_F");
    // --------------------------------------------------------

    // ------- Initialize temperature ----------
    Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
      T(n)=0.0;
      if(F(n)>=0.0) T(n)=TI(n)+(T_inf-TI(n))*tanh(F(n)/5.0/delx);
    } );
    Fence<NX,NY,NZ>::apply_bc(T);
    // -----------------------------------------

    // -- Reinitialize distance function --
    Ikat<NX,NY,NZ>::initialize<ENO2M, ENO2P>(F,0.0,D,true);
    Ikat<NX,NY,NZ>::solve_eikonal<Upwind1M, Upwind1P>(F,0.0,D,dmax         );
    Ikat<NX,NY,NZ>::solve_eikonal<Upwind2M, Upwind2P>(F,0.0,D,dmax         );
    Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) { D0(n)=D(n); } );
    // ------------------------------------

  } else {

    // ---- Read data from file -----
    int restart_timestep=param.getint("restart_timestep");
    std::string restart_dir=param.getstring("restart_dir");
    char timeext[20];
    sprintf(timeext,"%06d", restart_timestep);
    std::string timestamp = std::string(timeext);
    std::string D_file=restart_dir+"/Dendrite_D"+timestamp+".dat";
    std::string T_file=restart_dir+"/Dendrite_T"+timestamp+".dat";
    CollectiveReadScalarfromSingleFile(D_file, NX, NY, NZ, D);
    CollectiveReadScalarfromSingleFile(T_file, NX, NY, NZ, T);
    Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) { D0(n)=D(n); } );
    // Reset time counters
    current_timestep=restart_timestep;
    simtime+= current_timestep*param.getfloat("timestepsize");
    // -------------------------------

  }

  // ---------- Get interface temperature and speed ---------
  Faze<NX,NY,NZ>::get_interface_temperature(D,TI,S,A);
  Faze<NX,NY,NZ>::get_interface_speed(D,T,TI,S);
  // --------------------------------------------------------

  output.WriteScalarToFile(T ,0,"Dendrite_T");
  output.WriteScalarToFile(D ,0,"Dendrite_D");
  output.WriteScalarToFile(S ,0,"Dendrite_S");
  output.WriteScalarToFile(TI,0,"Dendrite_I");
// ---------------- End initialization -----------------------------------------
  {
    // Calculate area and perimeter
    Hedron<NX,NY,NZ> isosurface;
    Kokkos::View<double *> VOF("VOF", NP);
    VOF=isosurface.compute_volume(D,0.0);
    
    double Vtot=0.0;
    Kokkos::parallel_reduce(NP, KOKKOS_LAMBDA(const size_t &n, double &lsum) {
      lsum+=VOF(n);
    }, Kokkos::Sum<double>(Vtot));
    Vtot=boost::mpi::all_reduce(globalcomm, Vtot, std::plus<double>());

    Writer<NX,NY,NZ>::WriteValueToFile(simtime, Vtot/delz, "Area.csv");
    // ----------------------------
  }


  /* ---------------------------------------------------------------------- */
  typedef std::chrono::high_resolution_clock Time;
  typedef std::chrono::duration<float> fsec;
  auto start_clock=Time::now();
  for (int timestepcount=1+current_timestep; timestepcount<=param.getint("numtimesteps"); timestepcount++) {
    /* ---------------------------------------------------------------------- */
    // Other exit conditions to break out of the time loop
    if ( param.present("maxsimtime") && simtime > param.getfloat("maxsimtime") ) break ;
    auto current_clock=Time::now();
    fsec fs=current_clock-start_clock;
    if ( param.present("maxwalltime") && fs.count()/3600.0>param.getfloat("maxwalltime") ) break;
    /* ---------------------------------------------------------------------- */

// --------------------------- Begin solution loop  ------------------------------------
    {
       if(globalcomm.rank()==0) printf("At simtime = % 6e \n",simtime);
       double dt=timestepsize;
       ScalarFieldType KT1("KT1", NP);
       ScalarFieldType KT2("KT2", NP);
       ScalarFieldType KT3("KT3", NP);
       ScalarFieldType KT4("KT4", NP);
       ScalarFieldType KD1("KD1", NP);
       ScalarFieldType KD2("KD2", NP);
       ScalarFieldType KD3("KD3", NP);
       ScalarFieldType KD4("KD4", NP);

       ScalarFieldType TP("TP", NP);
       ScalarFieldType DP("DP", NP);

       Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
         D0(n)=D(n);
         DP(n)=D(n);
         TP(n)=T(n);
       } );

       Haegher<NX,NY,NZ,CentDerv2,CentDerv2>::calcRHS(DP,S,KD1);
       Gotham<NX,NY,NZ>::calcRHS(DP,TP,TI,KT1);
       Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
         DP(n) = D(n)-dt*KD1(n)*0.5 ;
         TP(n) = T(n)+dt*KT1(n)*0.5 ;
       } );
       Faze<NX,NY,NZ>::get_interface_temperature(DP,TI,S,A);
       Embroid<NX,NY,NZ>::correct_interface(D0,DP,TP,TI);
       Fence<NX,NY,NZ>::apply_bc(TP);

       Haegher<NX,NY,NZ,CentDerv2,CentDerv2>::calcRHS(DP,S,KD2);
       Gotham<NX,NY,NZ>::calcRHS(DP,TP,TI,KT2);
       Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
         DP(n) = D(n)-dt*KD1(n)*0.5 ;
         TP(n) = T(n)+dt*KT1(n)*0.5 ;
       } );
       Faze<NX,NY,NZ>::get_interface_temperature(DP,TI,S,A);
       Embroid<NX,NY,NZ>::correct_interface(D0,DP,TP,TI);
       Fence<NX,NY,NZ>::apply_bc(TP);

       Haegher<NX,NY,NZ,CentDerv2,CentDerv2>::calcRHS(DP,S,KD3);
       Gotham<NX,NY,NZ>::calcRHS(DP,TP,TI,KT3);
       Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
         DP(n) = D(n)-dt*KD1(n)*1.0 ;
         TP(n) = T(n)+dt*KT1(n)*1.0 ;
       } );
       Faze<NX,NY,NZ>::get_interface_temperature(DP,TI,S,A);
       Embroid<NX,NY,NZ>::correct_interface(D0,DP,TP,TI);
       Fence<NX,NY,NZ>::apply_bc(TP);

       Haegher<NX,NY,NZ,CentDerv2,CentDerv2>::calcRHS(DP,S,KD4);
       Gotham<NX,NY,NZ>::calcRHS(DP,TP,TI,KT4);
       Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
         DP(n) = D(n)-dt*(KD1(n)+2.0*KD2(n)+2.0*KD3(n)+KD4(n))/6.0 ;
         TP(n) = T(n)+dt*(KT1(n)+2.0*KT2(n)+2.0*KT3(n)+KT4(n))/6.0 ;
       } );
       Faze<NX,NY,NZ>::get_interface_temperature(DP,TI,S,A);
       Embroid<NX,NY,NZ>::correct_interface(D0,DP,TP,TI);
       Fence<NX,NY,NZ>::apply_bc(TP);

       Ikat<NX,NY,NZ>::initialize   <ENO2M, ENO2P>      (DP,0.0,D,true         );
       Ikat<NX,NY,NZ>::solve_eikonal<Upwind1M, Upwind1P>(DP,0.0,D,dmax         );
       Ikat<NX,NY,NZ>::solve_eikonal<Upwind2M, Upwind2P>(DP,0.0,D,dmax         );
       Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) { T(n)=TP(n); }  );
       Faze<NX,NY,NZ>::get_interface_temperature(D,TI,S,A);
       Embroid<NX,NY,NZ>::correct_interface(D0,D,T,TI);
       Faze<NX,NY,NZ>::get_interface_speed(D,T,TI,S);
       Fence<NX,NY,NZ>::apply_bc(T);
       // -----------------------------------------------------
     }
    simtime+=timestepsize;

    // Calculate area and perimeter
    Hedron<NX,NY,NZ> isosurface;
    Kokkos::View<double *> VOF("VOF", NP);
    VOF=isosurface.compute_volume(D,0.0);
    
    double Vtot=0.0;
    Kokkos::parallel_reduce(NP, KOKKOS_LAMBDA(const size_t &n, double &lsum) {
      lsum+=VOF(n);
    }, Kokkos::Sum<double>(Vtot));
    Vtot=boost::mpi::all_reduce(globalcomm, Vtot, std::plus<double>());

    Writer<NX,NY,NZ>::WriteValueToFile(simtime, Vtot/delz, "Area.csv");
    // ----------------------------

    //checkpoint under these conditions
    if( ( param.present("checkpointfrequency") && timestepcount%param.getint("checkpointfrequency")==0 )  ||
        ( param.present("checkpointinterval") && simtime>last_checkpoint_simtime+param.getfloat("checkpointinterval") ) ) {
        output.WriteScalarToFile(T ,timestepcount,"Dendrite_T");
        output.WriteScalarToFile(D ,timestepcount,"Dendrite_D");
        output.WriteScalarToFile(S ,timestepcount,"Dendrite_S");
        output.WriteScalarToFile(TI,timestepcount,"Dendrite_I");
        output.WriteScalarToFile(D2,timestepcount,"Dendrite_F");
    };
    /* ---------------------------------------------------------------------- */
  }
  auto finish_clock=Time::now();
  fsec fs=finish_clock-start_clock;
  if(globalcomm.rank()==0) printf("Time taken per step is %6.3f (secs) \n", fs.count()/param.getint("numtimesteps"));

  /* ---------------------------------------------------------------------- */
}
