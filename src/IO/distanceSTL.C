#include <fstream>
#include "boost/mpi.hpp"
#include "IO/Steel.h"
#include "FDM/Corduroy.h"
#include "FDM/Greige.h"
#include "RunParams.h"
#include "Utils.h"
#include "IO/CollectiveSingleFile.h"

Corduroy cartcomm;
RunParams param;
boost::mpi::communicator globalcomm;
Greige grid;

/* ---------------------------------------------------------------------- */
int main(int argc, char *argv[]){
  boost::mpi::environment env(argc, argv);

  int opt; std::string stlfile, inputfile;
  while ((opt = getopt(argc, argv, "i:s:")) != -1) {
    switch (opt) {
    case 'i':
      inputfile=std::string(optarg);
      break;
    case 's':
      stlfile=std::string(optarg);
      break;
    default: /* '?' */
      fprintf(stderr, "Usage: %s [-i inputfile] [-s stlfile] \n", argv[0]);
      exit(EXIT_FAILURE);
    }
  }

  Steel triangles;
  if(globalcomm.rank()==0) triangles=Steel(stlfile);
  broadcast(globalcomm, triangles, 0);
  if(triangles.size()==0) return(1);

  float xmin=+1e30, ymin=+1e30, zmin=+1e30;
  float xmax=-1e30, ymax=-1e30, zmax=-1e30;
  for(auto oneT: triangles) {
    for(int k=0; k<3; k++){
      vec3d v=oneT.vertex[k];
      if(v(0,0)<xmin) xmin=v(0,0);
      if(v(0,0)>xmax) xmax=v(0,0);
      if(v(1,0)<ymin) ymin=v(1,0);
      if(v(1,0)>ymax) ymax=v(1,0);
      if(v(2,0)<zmin) zmin=v(2,0);
      if(v(2,0)>zmax) zmax=v(2,0);
    }
  }

  if(globalcomm.rank()==0) {
    printf("STL file       bounds are [xmin, xmax]= % 12.9e % 12.9e\n", xmin, xmax);
    printf("STL file       bounds are [ymin, ymax]= % 12.9e % 12.9e\n", ymin, ymax);
    printf("STL file       bounds are [zmin, zmax]= % 12.9e % 12.9e\n", zmin, zmax);
  }

  param=RunParams(globalcomm, inputfile);
  if(globalcomm.rank()==0) param.print();

  if(param.present("ymin")) ymin=param.getfloat("ymin");
  if(param.present("ymax")) ymax=param.getfloat("ymax");
  if(param.present("zmin")) zmin=param.getfloat("zmin");
  if(param.present("zmax")) zmax=param.getfloat("zmax");

  if(globalcomm.rank()==0) {
    printf("input file     bounds are [xmin, xmax]= % 12.9e % 12.9e\n", xmin, xmax);
    printf("input file     bounds are [ymin, ymax]= % 12.9e % 12.9e\n", ymin, ymax);
    printf("input file     bounds are [zmin, zmax]= % 12.9e % 12.9e\n", zmin, zmax);
  }

  int NX=param.getint("NX");
  int NY=param.getint("NY");
  int NZ=param.getint("NZ");
  int px=param.getint("px");
  int py=param.getint("py");
  int pz=param.getint("pz"); // #ranks in each direction
  cartcomm=Corduroy(globalcomm, px, py, pz);

  double dely=(ymax-ymin)/double(NY*py);
  double delz=(zmax-zmin)/double(NZ*pz);
  double delx=dely;
  grid=Greige(0.5*(xmin+xmax)-0.5*(NX*px-1)*delx, ymin, zmin, delx, dely, delz);
  const double atol=1.e-3;
  const double dtol=1.e-3;
  const double dinf=10.0*delx;

  if(globalcomm.rank()==0) {
    printf("Brick expanded bounds are [xmin, xmax]= % 12.9e % 12.9e\n", grid.x(0), grid.x(NX*px-1));
    printf("Mesh resolutions: del[xyz] = %12.9e %12.9e %12.9e\n", delx, dely, delz);
  }

  /* ---------------------------------------------------------------------- */
  {
  double dlen=std::min(NX*delx, std::min(NY*dely, NZ*delz));
  triangles=Steel(triangles, dlen);
  size_t tmin=boost::mpi::all_reduce(globalcomm, triangles.size(), boost::mpi::minimum<size_t>());
  size_t tmax=boost::mpi::all_reduce(globalcomm, triangles.size(), boost::mpi::maximum<size_t>());
  if(globalcomm.rank()==0) printf("After refine 1, triangles min max count: %zu %zu\n", tmin, tmax);
  }

  /* ---------------------------------------------------------------------- */
  {
  //Remove triangles that are too far from this domain
  double x0=grid.x(cartcomm.x.rank()*NX+0   )-dinf;
  double y0=grid.y(cartcomm.y.rank()*NY+0   )-dinf;
  double z0=grid.z(cartcomm.z.rank()*NZ+0   )-dinf;
  double xL=grid.x(cartcomm.x.rank()*NX+NX-1)+dinf;
  double yL=grid.y(cartcomm.y.rank()*NY+NY-1)+dinf;
  double zL=grid.z(cartcomm.z.rank()*NZ+NZ-1)+dinf;
  auto removeTriangles = [&] (const tri3 oneT) -> bool {
    //Any one vertex is within domain
    for(int m=0; m<3; m++) {
      vec3d V=oneT.vertex[m];
      if( V[0]>x0 && V[0]<xL && V[1]>y0 && V[1]<yL && V[2]>z0 && V[2]<zL ) return(false);
    }
    // Centroid is within domain
      vec3d V=oneT.centroid;
      if( V[0]>x0 && V[0]<xL && V[1]>y0 && V[1]<yL && V[2]>z0 && V[2]<zL ) return(false);
    return(true);
  };
  triangles.erase(std::remove_if(triangles.begin(), triangles.end(), removeTriangles), triangles.end());
  size_t tmin=boost::mpi::all_reduce(globalcomm, triangles.size(), boost::mpi::minimum<size_t>());
  size_t tmax=boost::mpi::all_reduce(globalcomm, triangles.size(), boost::mpi::maximum<size_t>());
  if(globalcomm.rank()==0) printf("After  pruning, triangles min max count: %zu %zu\n", tmin, tmax);
  }

  /* ---------------------------------------------------------------------- */
  {
  triangles=Steel(triangles, 1.5*dinf);
  size_t tmin=boost::mpi::all_reduce(globalcomm, triangles.size(), boost::mpi::minimum<size_t>());
  size_t tmax=boost::mpi::all_reduce(globalcomm, triangles.size(), boost::mpi::maximum<size_t>());
  if(globalcomm.rank()==0) printf("After refine 2, triangles min max count: %zu %zu\n", tmin, tmax);
  }

  /* ---------------------------------------------------------------------- */

  double *Da=new double[NX*NY*NZ];
  Pique<double> Dq(Da, NX, NY, NZ);
  if(globalcomm.rank()==0) printf("%s percent complete: % 3.2f %%\n", Utils::now().c_str(), 100.0*(0.0)/NZ);

  for(int k=0; k<NZ; k++){
    #pragma omp parallel for collapse(2)
    for(int j=0; j<NY; j++){
      for(int i=0; i<NX; i++){
        vec3d P ( grid.x(cartcomm.x.rank()*NX+i),
                  grid.y(cartcomm.y.rank()*NY+j),
                  grid.z(cartcomm.z.rank()*NZ+k)  );
        Dq(i,j,k)=1e30;
        for(auto oneT: triangles) {
          vec3d V[3] = {oneT.vertex[0], oneT.vertex[1], oneT.vertex[2]};
          vec3d N = oneT.normal;
          vec3d C = oneT.centroid;
          if((P-C).norm()>dinf) continue;//Ignore triangles that are too far
          bool stop = false;
          // distance from plane
          vec3d Q = P-(N.dot(P-C))*N;
          vec3d QP=P-Q;
          vec3d V0Q =   Q-V[0],
                V1Q =   Q-V[1],
                V2Q =   Q-V[2],
                V0V1=V[1]-V[0],
                V0V2=V[2]-V[0];
          vec3d A1=V0Q.cross(V1Q),
                A2=V1Q.cross(V2Q),
                A3=V2Q.cross(V0Q),
                AT=V0V1.cross(V0V2);
          if(std::fabs(A1.norm()+A2.norm()+A3.norm()-AT.norm()) < atol) {
            if(QP.norm()<std::fabs(Dq(i,j,k))) {
              Dq(i,j,k) = QP.norm();
              if(QP.dot(N)<0.0) Dq(i,j,k)=-Dq(i,j,k);
            }
            continue;
          }
          // distances from edges
          for(int m=0; m<3; m++) {
            int mp1=(m+1)%3;
            vec3d L = V[mp1]-V[m];
                  L = L/L.norm();
            vec3d R = V[m]+L.dot(P-V[m])*L;
            vec3d RP= P-R;
            vec3d V1R =     R-V[m]  ,
                  V2R =     R-V[mp1],
                  V1V2=V[mp1]-V[m]  ;
            if((V1R.norm()+V2R.norm()-V1V2.norm())<dtol) {
              if(RP.norm()<std::fabs(Dq(i,j,k))) Dq(i,j,k) = RP.norm();
            }
          }
          // distances from vertices
          for(int m=0; m<3; m++) {
            vec3d VP = P-V[m];
            if(VP.norm()<std::fabs(Dq(i,j,k))) Dq(i,j,k) = VP.norm();
          }
        } // triangles loop
      } // i loop
    } // j loop
    globalcomm.barrier();
    if(globalcomm.rank()==0) printf("%s percent complete: % 3.2f %%\n", Utils::now().c_str(), 100.0*(k+1)/NZ);
  } // k loop

  CollectiveArraytoSingleFile ('w', "stlD.dat", NX, NY, NZ, 1, Da);
  if(globalcomm.rank()==0)
      WriteBOVforScalarinSingleFile("stlD.bov", NX, NY, NZ, "stlD.dat", "D");
  delete[] Da;
}

