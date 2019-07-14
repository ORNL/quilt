#ifndef ONDINE
#define ONDINE

#include "FDM/Yarn.h"
#include "FDM/Denim.h"
#include "FDM/Gossamer.h"
#include "FDM/CentDerv2.h"
#include "IBM/wtfcn.h"

// Ghost fluid method, Neumann BC

template<int NX, int NY, int NZ>
class Ondine {
  private:
    typedef Yarn::ScalarFieldType ScalarFieldType;
    typedef Yarn::VectorFieldType VectorFieldType;
    static const size_t NI = (NX  )*(NY  )*(NZ  );
    static const size_t NG = (NX+2)*(NY+2)*(NZ+2);
  public:
    /* ---------------------------------------------------------------------- */
    static void apply_ibc (ScalarFieldType P, ScalarFieldType D, double value=0.0) {
      ScalarFieldType dfdn("dfdn", NI);
      Kokkos::parallel_for(NI, KOKKOS_LAMBDA(const size_t& n) { dfdn(n)=value;});
      apply_ibc (P, D, dfdn);
    }

    /* ---------------------------------------------------------------------- */
    static void apply_ibc (ScalarFieldType P, ScalarFieldType D, ScalarFieldType dfdn, bool Psurf=false) {
      double delx=param.getfloat("delx");
      double dely=param.getfloat("dely");
      double delz=param.getfloat("delz");
      double scale[3]={1.0/delx, 1.0/dely, 1.0/delz};
      Kokkos::View<bool *> BB("BB", NI);
      Ikat<NX,NY,NZ>::mark_bounding_nodes(D, 0.0, BB);
      ScalarFieldType DG("DG",(NX+4)*(NY+4)*(NZ+4));
      ScalarFieldType PG("PG",(NX+4)*(NY+4)*(NZ+4));
      Gossamer<double,NX,NY,NZ,2,2,2,2,2,2>::fill_ghost(D,DG);
      Gossamer<double,NX,NY,NZ,2,2,2,2,2,2>::fill_ghost(P,PG);

      VectorFieldType N ("N" ,NI, 3);
      Denim<NX,NY,NZ,CentDerv2>::denimxyz(D, N, scale);
      Kokkos::parallel_for(NI, KOKKOS_LAMBDA(const size_t& n) {
        double mag=1e-12;
        for(int m=0; m<3; m++) mag+=N(n,m)*N(n,m);
        for(int m=0; m<3; m++) N(n,m)/=sqrt(mag);
      } );
      Kokkos::parallel_for(NI, KOKKOS_LAMBDA(const size_t& n) { if (BB(n) && D(n)<0.0) {
          int i,j,k;
          TUP::tie(i,j,k) = Inego<NX,NY,NZ>(n);
          size_t ng = Inego<NX+4,NY+4,NZ+4,-2,-2,-2>(i,j,k);
          double temp_d=0.0, temp_n=0.0;
          for(int in=-1; in<=1; in++) {
          for(int jn=-1; jn<=1; jn++) {
          for(int kn=-1; kn<=1; kn++) {
            size_t nn = Inego<NX+4,NY+4,NZ+4,-2,-2,-2>(i+in,j+jn,k+kn);
            if(DG(ng)*DG(nn)<0.0) {
              double dx = N(n,0)*(DG(nn)-DG(ng)) - in*delx ;
              double dy = N(n,1)*(DG(nn)-DG(ng)) - jn*dely ;
              double dz = N(n,2)*(DG(nn)-DG(ng)) - kn*delz ;
              double d  = sqrt( dx*dx + dy*dy + dz*dz );
              double wt = wtfcn(1.0,d/delx);
              temp_n+= wt * ( PG(nn)-dfdn(n)*std::fabs(DG(nn)) ) ;
              temp_d+= wt;
              if(Psurf) {
                P(n) = temp_n/temp_d;
              } else {
                P(n) = temp_n/temp_d - dfdn(n)*std::fabs(D(n))  ;
              };
            }
          }
          }
          }
      } } );
    }
    /* ---------------------------------------------------------------------- */
};

#endif
