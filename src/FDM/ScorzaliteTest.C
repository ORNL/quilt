#include <stdio.h>
#include "FDM/Yarn.h"
#include "FDM/Greige.h"
#include "FDM/Ikat.h"
#include "init/Sphere.h"
#include "IBM/Shayde.h"
#include "IBM/Draugr.h"
#include "IBM/Ondine.h"
#include "FDM/Scorzalite.h"
#include "IO/CollectiveSingleFile.h"

const int NX=24, NY=24, NZ=24;
const int px=2 , py=2 , pz=2 ;

RunParams param;
boost::mpi::communicator globalcomm;
Corduroy cartcomm;
Greige grid;

int main(int argc, char *argv[]){
  boost::mpi::environment env(argc, argv);
  Kokkos::ScopeGuard KokkosScopeGuard;
  if(globalcomm.rank()==0) Kokkos::DefaultExecutionSpace().print_configuration(std::cout);

  param.set("px", std::to_string(px));
  param.set("py", std::to_string(py));
  param.set("pz", std::to_string(pz));
  param.set("delx", "1.0");
  param.set("dely", "1.0");
  param.set("delz", "1.0");

  size_t NP=NX*NY*NZ;
  cartcomm=Corduroy(globalcomm, px, py, pz);
  grid=Greige(-0.5*(NX*px-1), -0.5*(NY*py-1), -0.5*(NZ*pz-1), 1.0, 1.0, 1.0);//Reinitialize for a 0,0,0 centered mesh

  if(globalcomm.rank()==0){
    std::cout << "Initialized MPI with " << globalcomm.size() << " ranks\n";
    std::cout << "Partitioned to cartesian topology  (" << px << "," << py << "," << pz << ")\n";
    std::cout << "Per MPI problem size ("               << NX << "," << NY << "," << NZ << ")\n";
  };

  double ri=0.4*0.5*(NX*px-1); // This should match the initialization
  double ro=0.6*0.5*(NX*px-1);
  Yarn::ScalarFieldType Di("Di", NP);
  Yarn::ScalarFieldType Do("Do", NP);
  initSphere(NP, NX, NY, NZ, Di);
  Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t& n) {
    Di(n)=Di(n)+0.4*0.5*(NX*px-1);//Sphere has 0.4xl instead of 0.4*0.5*xl;
    Do(n)=-Di(n)+ro-ri;
  } );
  Kokkos::View<bool *> BB("BB", NP);
  Ikat<NX,NY,NZ>::mark_bounding_nodes(Do, 0.0, BB);

  double Pi=2.0, Go=0.1;
  auto func_cylinder = KOKKOS_LAMBDA (double r){
    return Pi-Go*ro*log(r/ri);
  };
  auto func = KOKKOS_LAMBDA (double r){ //radius of sphere
    return Pi-Go*ro*ro*(1.0/ri-1.0/r);
  };
  //Flux is given by dF/dn=Ko*To^pwr
  const double pwr=1.5;
  double Ko=Go/std::pow(func(ro),pwr);

  Yarn::ScalarFieldType P    ("P", NP);
  Yarn::ScalarFieldType Psrf ("P", NP);
  Yarn::ScalarFieldType Pold ("P", NP);
  Yarn::ScalarFieldType dfdn ("f", NP);
  Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t& n) {
      int      i, j, k;
      TUP::tie(i, j, k) =  Inego<NX, NY, NZ>(n);
      P(n)=0.0;
      dfdn(n)=0.0;
  } );

  Draugr<NX,NY,NZ>::apply_ibc(P,Di,Pi);
  Shayde<NX,NY,NZ>::get_surface_value(P,Do,dfdn,Psrf);
  Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t& n) {
      if(BB(n)) dfdn(n)=Ko*std::pow(Psrf(n),pwr);
  } );
  Ondine<NX,NY,NZ>::apply_ibc(P,Do,dfdn);

  int niter=0, nupdt=0;
  double dtol=1e-5;
  int maxiter=50; //make it 500 for a full test
  do {
    niter++;
    Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t& n) { Pold(n) = P(n); } );
    Scorzalite<NX,NY,NZ>::advance(P);
    Draugr<NX,NY,NZ>::apply_ibc(P,Di,Pi);
    Shayde<NX,NY,NZ>::get_surface_value(P,Do,dfdn,Psrf);
    Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t& n) {
        if(BB(n)) dfdn(n)=Ko*std::pow(Psrf(n),pwr);
    } );
    Ondine<NX,NY,NZ>::apply_ibc(P,Do,dfdn);

    Kokkos::parallel_reduce(NP, KOKKOS_LAMBDA (const size_t& n, int& update) {
        if(Do(n)>0.0 && Di(n)>0.0 && (std::fabs(P(n)-Pold(n)) > dtol) ) update++;
    }, nupdt);
    nupdt=boost::mpi::all_reduce(globalcomm, nupdt, std::plus<double>());

    double err=0.0, cnt=0.0;
    Kokkos::parallel_reduce(NP, KOKKOS_LAMBDA(const size_t& n, double& lsum) {
      double diff=P(n)-func(ri+Di(n));
      if(Do(n)>0.0 && BB(n)) lsum+=diff*diff;
    }, err);
    Kokkos::parallel_reduce(NP, KOKKOS_LAMBDA(const size_t& n, double& lsum) {
      if(Do(n)>0.0 && BB(n)) lsum+=1.0;
    }, cnt);

    err=boost::mpi::all_reduce(globalcomm, err, std::plus<double>());
    cnt=boost::mpi::all_reduce(globalcomm, cnt, std::plus<double>());
    err=sqrt(err/cnt);
    if(globalcomm.rank()==0 && niter%10==0) printf("nupdt %6d L2-err %12.7e in %4d iteration\n", nupdt, err, niter);
  } while(nupdt>0 && niter<maxiter);

  if(globalcomm.rank()==0) printf("Scorzalite test took %4d iterations\n", niter);
  if(globalcomm.rank()==0) printf("Temperature on ro surface is %12.7e\n", func(ro));

  CollectiveWriteScalartoSingleFile("ScorzaliteP.dat", NX, NY, NZ, P);
  if(globalcomm.rank()==0)
      WriteBOVforScalarinSingleFile("ScorzaliteP.bov", NX, NY, NZ, "ScorzaliteP.dat", "P");

  CollectiveWriteScalartoSingleFile("ScorzaliteD.dat", NX, NY, NZ, Do);
  if(globalcomm.rank()==0)
      WriteBOVforScalarinSingleFile("ScorzaliteD.bov", NX, NY, NZ, "ScorzaliteD.dat", "D");

  return(0);
}

