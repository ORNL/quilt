#include <stdio.h>
#include "FDM/Yarn.h"
#include "FDM/Greige.h"
#include "FDM/Ikat.h"
#include "init/OneCylinder.h"
#include "IBM/Draugr.h"
#include "FDM/Scorzalite.h"
#include "IO/CollectiveSingleFile.h"

const int NX=24, NY=24, NZ=24;
const int px=1 , py=1 , pz=1 ;

RunParams param;
boost::mpi::communicator globalcomm;
Corduroy cartcomm;
Greige grid;

int main(int argc, char *argv[]){
  boost::mpi::environment env(argc, argv);
  Kokkos::initialize();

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

  Yarn::ScalarFieldType Di("Di", NP);
  Yarn::ScalarFieldType Do("Do", NP);
  initOneCylinder(NP, NX, NY, NZ, Di);
  Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t& n) {
    Do(n)=-Di(n)+0.2*0.5*(NX*px-1);
  } );
  Kokkos::View<bool *> BB("BB", NP);
  Ikat<NX,NY,NZ>::mark_bounding_nodes(Do, 0.0, BB);

  Yarn::ScalarFieldType P    ("P", NP);
  Yarn::ScalarFieldType Pold ("P", NP);
  Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t& n) {
      int      i, j, k;
      TUP::tie(i, j, k) =  Inego<NX, NY, NZ>(n);
      P(n)=0.0;
  } );

  auto func = KOKKOS_LAMBDA (double Di){
    double r=Di+0.4*0.5*(NX*px-1);
    return (2.0-1.0)*log(r/(0.4*0.5*(NX*px-1)))/log(0.4/0.6) + 2.0;
  };
  Draugr<NX,NY,NZ>::apply_ibc(P,Di,2.0);
  Draugr<NX,NY,NZ>::apply_ibc(P,Do,1.0);

  int niter=0, nupdt=0;
  double dtol=1e-8;
  int maxiter=500;
  do {
    niter++;
    Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t& n) { Pold(n) = P(n); } );
    Scorzalite<NX,NY,NZ>::advance(P);
    Draugr<NX,NY,NZ>::apply_ibc(P,Di,2.0);
    Draugr<NX,NY,NZ>::apply_ibc(P,Do,1.0);

    Kokkos::parallel_reduce(NP, KOKKOS_LAMBDA (const size_t& n, int& update) {
        if(std::fabs(P(n)-Pold(n)) > dtol) update++;
    }, nupdt);
    nupdt=boost::mpi::all_reduce(globalcomm, nupdt, std::plus<double>());

    double err=0.0, cnt=0.0;
    Kokkos::parallel_reduce(NP, KOKKOS_LAMBDA(const size_t& n, double& lsum) {
      double diff=P(n)-func(Di(n));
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

  CollectiveWriteScalartoSingleFile("ScorzaliteP.dat", NX, NY, NZ, Pold);
  if(globalcomm.rank()==0)
      WriteBOVforScalarinSingleFile("ScorzaliteP.bov", NX, NY, NZ, "ScorzaliteP.dat", "P");

  CollectiveWriteScalartoSingleFile("ScorzaliteD.dat", NX, NY, NZ, Do);
  if(globalcomm.rank()==0)
      WriteBOVforScalarinSingleFile("ScorzaliteD.bov", NX, NY, NZ, "ScorzaliteD.dat", "D");

  Kokkos::finalize();
  return(0);
}

