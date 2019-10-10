#ifndef IGRAD_
#define IGRAD_

#include "FDM/Yarn.h"
#include "FDM/Denim.h"
#include "FDM/Gossamer.h"
#include "FDM/CentDerv2.h"
#include "FDM/Lendl.h"
#include "IBM/wtfcn.h"

template<int NX, int NY, int NZ>
class Igrad {
  private:
    typedef Yarn::ScalarFieldType ScalarFieldType;
    typedef Yarn::VectorFieldType VectorFieldType;
    static const size_t NI = (NX  )*(NY  )*(NZ  );
    static const size_t NG = (NX+2)*(NY+2)*(NZ+2);

  public:
    static void mark_extra_bounding_nodes( Kokkos::View<bool *> BB) {
      Kokkos::View<bool *> BG("BG", NG);
      Gossamer<bool,NX,NY,NZ,1,1,1,1,1,1>::fill_ghost(BB,BG,true,false);
      Kokkos::parallel_for(NI, KOKKOS_LAMBDA(const size_t n) { if(!BB(n)) {
          int      i, j, k;
          TUP::tie(i, j, k) = Inego<NX,NY,NZ>(n) ;
          if (
             BG(Inego<NX+2, NY+2, NZ+2, -1, -1, -1>(i-1, j  , k  ))
          || BG(Inego<NX+2, NY+2, NZ+2, -1, -1, -1>(i+1, j  , k  ))
          || BG(Inego<NX+2, NY+2, NZ+2, -1, -1, -1>(i  , j-1, k  ))
          || BG(Inego<NX+2, NY+2, NZ+2, -1, -1, -1>(i  , j+1, k  ))
          || BG(Inego<NX+2, NY+2, NZ+2, -1, -1, -1>(i  , j  , k-1))
          || BG(Inego<NX+2, NY+2, NZ+2, -1, -1, -1>(i  , j  , k+1))
          ) { BB(n)=true; }
      } } );
    }

    /* ----------- returns dT/dn+ at F=0 --------------- */
    // T_gamma is temperature along F=0 iso-contour
    static void get_interface_gradient ( 
                  ScalarFieldType P  ,   /*  T        */ 
                  ScalarFieldType D  ,   /*  F        */ 
                  ScalarFieldType G  ,   /*  dTdn     */ 
                  ScalarFieldType TI     /*  T_gamma  */ 
                                       ) {

      double delx=param.getfloat("delx");
      double dely=param.getfloat("dely");
      double delz=param.getfloat("delz");

      ScalarFieldType DG("DG",(NX+2)*(NY+2)*(NZ+2));
      ScalarFieldType PG("PG",(NX+2)*(NY+2)*(NZ+2));
      ScalarFieldType TG("TG",(NX+2)*(NY+2)*(NZ+2));
      Gossamer<double,NX,NY,NZ,1,1,1,1,1,1>::fill_ghost(D ,DG);
      Gossamer<double,NX,NY,NZ,1,1,1,1,1,1>::fill_ghost(P ,PG);
      Gossamer<double,NX,NY,NZ,1,1,1,1,1,1>::fill_ghost(TI,TG);

      VectorFieldType N("N", NI, 3);
      Lendl<NX,NY,NZ>::normal(D,N);

      Kokkos::View<bool *> BB("BB", NI);
      Ikat<NX,NY,NZ>::mark_bounding_nodes(D, 0.0, BB);
      //mark_extra_bounding_nodes(BB);

      Kokkos::parallel_for(NI, KOKKOS_LAMBDA(const size_t& n) {
        if (BB(n)) {
          int i,j,k;
          TUP::tie(i,j,k) = Inego<NX,NY,NZ>(n);
          size_t ng = Inego<NX+2,NY+2,NZ+2,-1,-1,-1>(i,j,k);
          double temp_d=0.0, temp_n=0.0;
          for(int in=-1; in<=1; in++) {
          for(int jn=-1; jn<=1; jn++) {
          for(int kn=-1; kn<=1; kn++) {
            size_t nn = Inego<NX+2,NY+2,NZ+2,-1,-1,-1>(i+in,j+jn,k+kn);
            if(DG(nn)>=0.0/* && (jn==0 || in==0) && kn==0*/) {
              double dx = N(n,0)*(DG(nn)-DG(ng)) - in*delx ;
              double dy = N(n,1)*(DG(nn)-DG(ng)) - jn*dely ;
              double dz = N(n,2)*(DG(nn)-DG(ng)) - kn*delz ;
              double d  = sqrt( dx*dx + dy*dy + dz*dz );
              double st = std::fmax(std::fmax(std::fabs(N(n,0)) ,
                                              std::fabs(N(n,1))),
                                              std::fabs(N(n,2))) ;
              double wt = wtfcn(std::fabs(DG(nn)/delx),d/delx/*,1./st*/);
              temp_n+= wt * (PG(nn) - TG(nn))/(DG(nn)+1e-12*delx) ;
              temp_d+= wt;
            }
          }
          }
          }
          G(n) = temp_n/temp_d ;
        }
      } );
    }
    /* ---------------------------------------------------------------------- */

    // Use flip = true for dTdn- at F=0 
    static void get_interface_gradient (
             ScalarFieldType P  , 
             ScalarFieldType D  , 
             ScalarFieldType G  , 
             ScalarFieldType TI , 
             bool flip                 ) {
      if(flip) {
        ScalarFieldType DF ("DF", NI);
        Kokkos::parallel_for(NI, KOKKOS_LAMBDA(const size_t n) { DF(n)=-D(n); } );
        get_interface_gradient (P,DF,G,TI);
        Kokkos::parallel_for(NI, KOKKOS_LAMBDA(const size_t n) { G(n)=-G(n); } );
      } else {
        get_interface_gradient(P,D,G,TI);
      }
    }

    // Use value = T_gamma = constant if F=0 has uniform value
    static void get_interface_gradient (
                 ScalarFieldType P  , 
                 ScalarFieldType D  , 
                 ScalarFieldType G  , 
                 double value=0.0      ) {
        ScalarFieldType TI ("TI", NI);
        Kokkos::parallel_for(NI, KOKKOS_LAMBDA(const size_t n) { 
          TI(n)=value; 
        } );
        get_interface_gradient (P,D ,G,TI);
    }

    // Use flip and value as mentioned above
    static void get_interface_gradient (
                  ScalarFieldType P , 
                  ScalarFieldType D , 
                  ScalarFieldType G , 
                  double value      , 
                  bool flip            ) {
      if(flip) {
        ScalarFieldType DF ("DF", NI);
        ScalarFieldType TI ("TI", NI);
        Kokkos::parallel_for(NI, KOKKOS_LAMBDA(const size_t n) { 
          TI(n)=value; 
          DF(n)=-D(n); 
        } );
        get_interface_gradient (P,DF,G,TI);
        Kokkos::parallel_for(NI, KOKKOS_LAMBDA(const size_t n) { 
          G(n)=-G(n); 
        } );
      } else {
        ScalarFieldType TI ("TI", NI);
        Kokkos::parallel_for(NI, KOKKOS_LAMBDA(const size_t n) { 
          TI(n)=value;
        } );
        get_interface_gradient (P,D ,G,TI);
      }
    }
};

#endif
