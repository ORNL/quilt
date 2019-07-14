#ifndef STAGGERED_H
#define STAGGERED_H 

#include <cfloat>
#include <Kokkos_Core.hpp>
#include "FDM/Yarn.h"
#include "FDM/Inego.h"
#include "FDM/Gossamer.h"
#include "FDM/Average1.h"

#if defined(__CUDACC__)
  #include <thrust/tuple.h>
  namespace TUP=thrust;
#else
  #include <tuple>
  namespace TUP=std;
#endif

template<int NX, int NY, int NZ>
class Staggered {
  private: 
    typedef Kokkos::DefaultExecutionSpace::size_type size_type;
    typedef typename Yarn::StridedScalarFieldType      StridedScalarFieldType;     
    typedef typename Yarn::ScalarFieldType      ScalarFieldType;     
    typedef typename Yarn::VectorFieldType      VectorFieldType;     
    typedef typename Yarn::TensorFieldType      TensorFieldType;     
    static const size_type NP=NX*NY*NZ; 
    typedef typename Kokkos::View<double**> StaggeredVectorType;

  public:
    /* ---------------------------------------------------------------- */
    // Interpolations between momentum nodes
    /* ---------------------------------------------------------------- */
    static void U2V(StridedScalarFieldType A, StridedScalarFieldType B) {
      StridedScalarFieldType t("t", NP);
      AverageYP(A,t);
      AverageXM(t,B);
    }
    static void W2V(StridedScalarFieldType A, StridedScalarFieldType B) {
      StridedScalarFieldType t("t", NP);
      AverageYP(A,t);
      AverageZM(t,B);
    }
    static void V2U(StridedScalarFieldType A, StridedScalarFieldType B) {
      StridedScalarFieldType t("t", NP);
      AverageXP(A,t); 
      AverageYM(t,B);
    }
    static void W2U(StridedScalarFieldType A, StridedScalarFieldType B) {
      StridedScalarFieldType t("t", NP);
      AverageXP(A,t);
      AverageZM(t,B);
    }
    static void U2W(StridedScalarFieldType A, StridedScalarFieldType B) {
      StridedScalarFieldType t("t", NP);
      AverageZP(A,t);
      AverageXM(t,B);
    }
    static void V2W(StridedScalarFieldType A, StridedScalarFieldType B) {
      StridedScalarFieldType t("t", NP);
      AverageZP(A,t);
      AverageYM(t,B);
    }
    /* ---------------------------------------------------------------- */

    /* ---------------------------------------------------------------- */
    // Interpolations from P node to corners
    /* ---------------------------------------------------------------- */
    static void P2UV(StridedScalarFieldType A, StridedScalarFieldType B) {
      StridedScalarFieldType t("t", NP);
      AverageXP(A,t);
      AverageYP(t,B);
    }
    static void P2VW(StridedScalarFieldType A, StridedScalarFieldType B) {
      StridedScalarFieldType t("t", NP);
      AverageYP(A,t);
      AverageZP(t,B);
    }
    static void P2WU(StridedScalarFieldType A, StridedScalarFieldType B) {
      StridedScalarFieldType t("t", NP);
      AverageZP(A,t); 
      AverageXP(t,B);
    }
    /* ---------------------------------------------------------------- */

    /* ---------------------------------------------------------------- */
    // Interpolations from P node to momentum nodes (cell faces)
    /* ---------------------------------------------------------------- */
    static void P2U(StridedScalarFieldType A, StridedScalarFieldType B) {
      AverageXP(A,B);
    }
    static void P2V(StridedScalarFieldType A, StridedScalarFieldType B) {
      AverageYP(A,B);
    }
    static void P2W(StridedScalarFieldType A, StridedScalarFieldType B) {
      AverageZP(A,B);
    }
    static void P2F(StridedScalarFieldType A, VectorFieldType B) {
      P2U(A, Kokkos::subview(B, Kokkos::ALL(), 0));
      P2V(A, Kokkos::subview(B, Kokkos::ALL(), 1));
      P2W(A, Kokkos::subview(B, Kokkos::ALL(), 2));
    }
    /* ---------------------------------------------------------------- */

    /* ---------------------------------------------------------------- */
    // Interpolations from momentum node to P node
    /* ---------------------------------------------------------------- */
    static void U2P(StridedScalarFieldType A, StridedScalarFieldType B) {
      AverageXM(A,B);
    }
    static void V2P(StridedScalarFieldType A, StridedScalarFieldType B) {
      AverageYM(A,B);
    }
    static void W2P(StridedScalarFieldType A, StridedScalarFieldType B) {
      AverageZM(A,B);
    }
    static void get_velocity(StaggeredVectorType V, VectorFieldType S) {
      U2P( Kokkos::subview(V, Kokkos::ALL(), 0), 
           Kokkos::subview(S, Kokkos::ALL(), 0));
      V2P( Kokkos::subview(V, Kokkos::ALL(), 1), 
           Kokkos::subview(S, Kokkos::ALL(), 1));
      W2P( Kokkos::subview(V, Kokkos::ALL(), 2), 
           Kokkos::subview(S, Kokkos::ALL(), 2));
    }
    static void get_velocity( StridedScalarFieldType U, 
                              StridedScalarFieldType V, 
                              StridedScalarFieldType W, 
                              VectorFieldType S) {
      U2P(U,Kokkos::subview(S, Kokkos::ALL(), 0));
      V2P(V,Kokkos::subview(S, Kokkos::ALL(), 1));
      W2P(W,Kokkos::subview(S, Kokkos::ALL(), 2));
    }
    /* ---------------------------------------------------------------- */

    /* ---------------------------------------------------------------- */
    /* 
       Interpolates from P node to momentum nodes
       e.g. for V momentum, density and viscosity
       are needed at face centers for V cell
      
            *-----x-----*
            |     P     |
            |           |
            +     o     + 
            |     V     |
            |           |
            *-----x-----*
                  P
             x: P nodes
             o: V nodes
             *: U nodes
             +: Face centers for V cell
     */
    /* ---------------------------------------------------------------- */
    static void P2M (StridedScalarFieldType F, TensorFieldType Fm) {
      const double scale[3] = {1.,1.,1.};
      VectorFieldType tmpV("tmpV", NP,3);
      //Denim<NX,NY,NZ,Average1P>::denimxyz(F,tmpV,scale);
      //AverageCorrection(F, tmpV);
      AverageXYZP(F,tmpV);
      for (int p=0; p<3; p++) {
        AverageXYZM(
          (StridedScalarFieldType) Kokkos::subview(tmpV, Kokkos::ALL(), p),
          (VectorFieldType) Kokkos::subview(Fm, Kokkos::ALL(), p, Kokkos::ALL()));
        //Denim<NX,NY,NZ,Average1M>::denimxyz(
        //  (StridedScalarFieldType) Kokkos::subview(tmpV, Kokkos::ALL(), p),
        //  (VectorFieldType) Kokkos::subview(Fm, Kokkos::ALL(), p, Kokkos::ALL()),
        //  scale);
        //AverageCorrection(
        //  (StridedScalarFieldType) Kokkos::subview(tmpV, Kokkos::ALL(), p),
        //  (VectorFieldType) Kokkos::subview(Fm, Kokkos::ALL(), p, Kokkos::ALL()));
        Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) { 
          Fm(n,p,p) = F(n); 
        } );
      }
    }
    /* ---------------------------------------------------------------- */

    /* ---------------------------------------------------------------- */
    // Denim returns zero when periodic and has only one grid point in a 
    // direction. Therefore, following AverageCorrection functions are
    // written to copy function values and overwrite Denim. 
    /* ---------------------------------------------------------------- */
    static void AverageCorrection( StridedScalarFieldType F, 
                                          VectorFieldType FF) {
      AverageCorrectionX(F, Kokkos::subview(FF, Kokkos::ALL(), 0));
      AverageCorrectionY(F, Kokkos::subview(FF, Kokkos::ALL(), 1));
      AverageCorrectionZ(F, Kokkos::subview(FF, Kokkos::ALL(), 2));
    }
    static void AverageCorrectionX( StridedScalarFieldType F, 
                                    StridedScalarFieldType FF) {
      if(param.getbool("periodic_x") && NX==1) 
        Kokkos::deep_copy(FF, F);
    }
    static void AverageCorrectionY( StridedScalarFieldType F, 
                                    StridedScalarFieldType FF) {
      if(param.getbool("periodic_y") && NY==1) 
        Kokkos::deep_copy(FF, F);
    }
    static void AverageCorrectionZ( StridedScalarFieldType F, 
                                    StridedScalarFieldType FF) {
      if(param.getbool("periodic_z") && NZ==1) 
        Kokkos::deep_copy(FF, F);
    }
    /* ---------------------------------------------------------------- */

    /* ---------------------------------------------------------------- */
    // Averaging functions with AverageCorrections applied.
    /* ---------------------------------------------------------------- */
    static void AverageXP( StridedScalarFieldType A, 
                           StridedScalarFieldType B) {
      Denim<NX,NY,NZ,Average1P>::denimx(A,B,1.0);
      AverageCorrectionX(A,B);
    }
    static void AverageXM( StridedScalarFieldType A, 
                           StridedScalarFieldType B) {
      Denim<NX,NY,NZ,Average1M>::denimx(A,B,1.0);
      AverageCorrectionX(A,B);
    }
    static void AverageYP( StridedScalarFieldType A, 
                           StridedScalarFieldType B) {
      Denim<NX,NY,NZ,Average1P>::denimy(A,B,1.0);
      AverageCorrectionY(A,B);
    }
    static void AverageYM( StridedScalarFieldType A, 
                           StridedScalarFieldType B) {
      Denim<NX,NY,NZ,Average1M>::denimy(A,B,1.0);
      AverageCorrectionY(A,B);
    }
    static void AverageZP( StridedScalarFieldType A, 
                           StridedScalarFieldType B) {
      Denim<NX,NY,NZ,Average1P>::denimz(A,B,1.0);
      AverageCorrectionZ(A,B);
    }
    static void AverageZM( StridedScalarFieldType A, 
                           StridedScalarFieldType B) {
      Denim<NX,NY,NZ,Average1M>::denimz(A,B,1.0);
      AverageCorrectionZ(A,B);
    }
    static void AverageXYZP( StridedScalarFieldType A, 
                                    VectorFieldType B) {
      AverageXP(A,Kokkos::subview(B, Kokkos::ALL(), 0));
      AverageYP(A,Kokkos::subview(B, Kokkos::ALL(), 1));
      AverageZP(A,Kokkos::subview(B, Kokkos::ALL(), 2));
    }
    static void AverageXYZM( StridedScalarFieldType A, 
                                    VectorFieldType B) {
      AverageXM(A,Kokkos::subview(B, Kokkos::ALL(), 0));
      AverageYM(A,Kokkos::subview(B, Kokkos::ALL(), 1));
      AverageZM(A,Kokkos::subview(B, Kokkos::ALL(), 2));
    }
    /* ---------------------------------------------------------------- */
      
};

#endif

