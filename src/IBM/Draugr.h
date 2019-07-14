#ifndef DRAUGR
#define DRAUGR

#include "FDM/Yarn.h"
#include "FDM/Denim.h"
#include "FDM/Gossamer.h"
#include "FDM/CentDerv2.h"
#include "FDM/Lendl.h"
#include "IBM/wtfcn.h"

// Ghost fluid method, Dirichlet BC
// -ve level set is ghost fluid

template<int NX, int NY, int NZ>
class Draugr {
  private:
    typedef Yarn::ScalarFieldType ScalarFieldType;
    typedef Yarn::VectorFieldType VectorFieldType;
    static const size_t NI = (NX  )*(NY  )*(NZ  );
    static const size_t NG = (NX+2)*(NY+2)*(NZ+2);
  public:
    /* ---------------------------------------------------------------------- */
    static void apply_ibc (ScalarFieldType P, ScalarFieldType D, double value=0.0) {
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
      Lendl<NX,NY,NZ>::normal(D,N);
      Kokkos::parallel_for(NI, KOKKOS_LAMBDA(const size_t& n) { if (BB(n) && D(n)<0.0) {
          int i,j,k;
          TUP::tie(i,j,k) = Inego<NX,NY,NZ>(n);
          size_t ng = Inego<NX+4,NY+4,NZ+4,-2,-2,-2>(i,j,k);
          double temp_d=0.0, temp_n=0.0;
          for(int in=-2; in<=2; in++) {
          for(int jn=-2; jn<=2; jn++) {
          for(int kn=-2; kn<=2; kn++) {
            size_t nn = Inego<NX+4,NY+4,NZ+4,-2,-2,-2>(i+in,j+jn,k+kn);
            if(DG(ng)*DG(nn)<0.0) {
              double dx = N(n,0)*(DG(nn)-DG(ng)) - in*delx ;
              double dy = N(n,1)*(DG(nn)-DG(ng)) - jn*dely ;
              double dz = N(n,2)*(DG(nn)-DG(ng)) - kn*delz ;
              double d  = sqrt( dx*dx + dy*dy + dz*dz );
              double wt = wtfcn(std::fabs(DG(nn)/delx),d/delx);
              temp_n+= wt * (value - PG(nn))/(std::fabs(DG(nn))+1e-12*delx) ;
              temp_d+= wt;
              P(n) = value + std::fabs(D(n))*temp_n/temp_d ;
            }
          }
          }
          }
      } } );
    }
    /* ---------------------------------------------------------------------- */
    static void apply_ibc (ScalarFieldType P, ScalarFieldType D, ScalarFieldType TI) {
      double delx=param.getfloat("delx");
      double dely=param.getfloat("dely");
      double delz=param.getfloat("delz");
      double scale[3]={1.0/delx, 1.0/dely, 1.0/delz};
      Kokkos::View<bool *> BB("BB", NI);
      Ikat<NX,NY,NZ>::mark_bounding_nodes(D, 0.0, BB);
      ScalarFieldType DG("DG",(NX+4)*(NY+4)*(NZ+4));
      ScalarFieldType PG("PG",(NX+4)*(NY+4)*(NZ+4));
      ScalarFieldType TG("TG",(NX+4)*(NY+4)*(NZ+4));
      Gossamer<double,NX,NY,NZ,2,2,2,2,2,2>::fill_ghost(D ,DG);
      Gossamer<double,NX,NY,NZ,2,2,2,2,2,2>::fill_ghost(P ,PG);
      Gossamer<double,NX,NY,NZ,2,2,2,2,2,2>::fill_ghost(TI,TG);

      VectorFieldType N ("N" ,NI, 3);
      Lendl<NX,NY,NZ>::normal(D,N);
      Kokkos::parallel_for(NI, KOKKOS_LAMBDA(const size_t& n) { if (BB(n) && D(n)<0.0) {
          int i,j,k;
          TUP::tie(i,j,k) = Inego<NX,NY,NZ>(n);
          size_t ng = Inego<NX+4,NY+4,NZ+4,-2,-2,-2>(i,j,k);
          double temp_d=0.0, temp_n=0.0;
          for(int in=-2; in<=2; in++) {
          for(int jn=-2; jn<=2; jn++) {
          for(int kn=-2; kn<=2; kn++) {
            size_t nn = Inego<NX+4,NY+4,NZ+4,-2,-2,-2>(i+in,j+jn,k+kn);
            if(DG(ng)*DG(nn)<0.0) {
              double dx = N(n,0)*(DG(nn)-DG(ng)) - in*delx ;
              double dy = N(n,1)*(DG(nn)-DG(ng)) - jn*dely ;
              double dz = N(n,2)*(DG(nn)-DG(ng)) - kn*delz ;
              double d  = sqrt( dx*dx + dy*dy + dz*dz );
              double wt = wtfcn(std::fabs(DG(nn)/delx),d/delx);
              temp_n+= wt * (TG(nn) - PG(nn))/(std::fabs(DG(nn))+1e-12*delx) ;
              temp_d+= wt;
              P(n) = TI(n) + std::fabs(D(n))*temp_n/temp_d ;
            }
          }
          }
          }
      } } );
    }
    /* ---------------------------------------------------------------------- */

    static void apply_ibc (ScalarFieldType P, ScalarFieldType D, bool flip, double value=0.0) {
      if(flip) {
        ScalarFieldType DF ("DF", NI);
        Kokkos::parallel_for(NI, KOKKOS_LAMBDA(const size_t n) { DF(n)=-D(n); } );
        apply_ibc (P,DF,value);
      } else apply_ibc(P,D,value);
    }

    static void apply_ibc (ScalarFieldType P, ScalarFieldType D, bool flip, ScalarFieldType TI) {
      if(flip) {
        ScalarFieldType DF ("DF", NI);
        Kokkos::parallel_for(NI, KOKKOS_LAMBDA(const size_t n) { DF(n)=-D(n); } );
        apply_ibc (P,DF,TI);
      } else apply_ibc(P,D,TI);
    }
};

#endif
