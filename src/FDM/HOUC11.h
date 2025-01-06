#ifndef HOUC11_H
#define HOUC11_H

#include "FDM/Tulle.h"
#include "FDM/Inego.h"

#if defined(__CUDACC__) || defined(__HIPCC__)
  #include <thrust/tuple.h>
  namespace TUP=thrust;
#else
  #include <tuple>
  namespace TUP=std;
#endif

// ################################################################################################################ //
//                                                                                                                  //
//                                        11th ORDER UPSTREAM CENTRAL OPERATOR                                      //
//                                         Reduced order near domain boundary                                       //
//                                                                                                                  //
// ################################################################################################################ //

// ---------- (UC11-) op ------------
template<int NX, int NY, int NZ>
class HOUC11M {
  public:
    static const int NH=6;

  private:
    typedef typename Yarn::StridedScalarFieldType         Field1DVarType;
    typedef typename Tulle<NX,NY,NZ>::StridedFieldVarType StridedFieldVarType;

    // 11th order coefficients
    static constexpr double a11m6 =     1. / 2772. ;
    static constexpr double a11m5 = -   1. /  210. ;
    static constexpr double a11m4 =     5. /  168. ;
    static constexpr double a11m3 = -   5. /   42. ;
    static constexpr double a11m2 =     5. /   14. ;
    static constexpr double a11m1 = -   1. /    1. ;
    static constexpr double a1100 =     1. /    6. ;
    static constexpr double a11p1 =     5. /    7. ;
    static constexpr double a11p2 = -   5. /   28. ;
    static constexpr double a11p3 =     5. /  126. ;
    static constexpr double a11p4 = -  47. / 9240. ;
    static constexpr double a11p5 = -   1. / 2310. ;

    // 9th order coefficients
    static constexpr double a09m5 = -   1. /  630. ;
    static constexpr double a09m4 =     1. /   56. ;
    static constexpr double a09m3 = -   2. /   21. ;
    static constexpr double a09m2 =     1. /    3. ;
    static constexpr double a09m1 = -   1. /    1. ;
    static constexpr double a0900 =     1. /    5. ;
    static constexpr double a09p1 =     2. /    3. ;
    static constexpr double a09p2 = -   1. /    7. ;
    static constexpr double a09p3 =     1. /    42 ;
    static constexpr double a09p4 = -   1. /  504. ;

    // 7th order coefficients
    static constexpr double a07m4 =     3. /  420. ;
    static constexpr double a07m3 = -  28. /  420. ;
    static constexpr double a07m2 =   126. /  420. ;
    static constexpr double a07m1 = - 420. /  420. ;
    static constexpr double a0700 =   105. /  420. ;
    static constexpr double a07p1 =   252. /  420. ;
    static constexpr double a07p2 = -  42. /  420. ;
    static constexpr double a07p3 =     4. /  420. ;

    // 5th order coefficients
    static constexpr double a05m3 =   - 2. /   60. ;
    static constexpr double a05m2 =    15. /   60. ;
    static constexpr double a05m1 =   -60. /   60. ;
    static constexpr double a0500 =    20. /   60. ;
    static constexpr double a05p1 =    30. /   60. ;
    static constexpr double a05p2 =   - 3. /   60. ;

    // 3rd order coefficients
    static constexpr double a03m2 =     1. /    6. ;
    static constexpr double a03m1 = -   6. /    6. ;
    static constexpr double a0300 =     3. /    6. ;
    static constexpr double a03p1 =     2. /    6. ;

    // 1st order coefficients
    static constexpr double a01m1 = -   1. /    1. ;
    static constexpr double a0100 =     1. /    1. ;

  public: 
    struct dfdx{
      static_assert(NX==1 || NX>12, "HOUC11 requires 12+ points");
      StridedFieldVarType f; 
      Field1DVarType df; 
      double scale; 
      dfdx(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {}; 
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,NH,0,0>(n);
                         df(l) = (   a11m6*f( i-6 , j   , k   )
                                   + a11m5*f( i-5 , j   , k   )
                                   + a11m4*f( i-4 , j   , k   )
                                   + a11m3*f( i-3 , j   , k   )
                                   + a11m2*f( i-2 , j   , k   )
                                   + a11m1*f( i-1 , j   , k   )
                                   + a1100*f( i   , j   , k   )
                                   + a11p1*f( i+1 , j   , k   )
                                   + a11p2*f( i+2 , j   , k   )
                                   + a11p3*f( i+3 , j   , k   )
                                   + a11p4*f( i+4 , j   , k   )
                                   + a11p5*f( i+5 , j   , k   ) )*scale ;
      }
    };

    struct dfdy{
      static_assert(NY==1 || NY>12, "HOUC11 requires 12+ points");
      StridedFieldVarType f; 
      Field1DVarType df; 
      double scale; 
      dfdy(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {}; 
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,NH,0>(n);
                         df(l) = (   a11m6*f( i   , j-6 , k   )
                                   + a11m5*f( i   , j-5 , k   )
                                   + a11m4*f( i   , j-4 , k   )
                                   + a11m3*f( i   , j-3 , k   )
                                   + a11m2*f( i   , j-2 , k   )
                                   + a11m1*f( i   , j-1 , k   )
                                   + a1100*f( i   , j   , k   )
                                   + a11p1*f( i   , j+1 , k   )
                                   + a11p2*f( i   , j+2 , k   )
                                   + a11p3*f( i   , j+3 , k   )
                                   + a11p4*f( i   , j+4 , k   )
                                   + a11p5*f( i   , j+5 , k   ) )*scale ;
      }
    };

    struct dfdz{
      static_assert(NZ==1 || NZ>12, "HOUC11 requires 12+ points");
      StridedFieldVarType f; 
      Field1DVarType df; 
      double scale; 
      dfdz(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {}; 
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,0,NH>(n);
                         df(l) = (   a11m6*f( i   , j   , k-6 )
                                   + a11m5*f( i   , j   , k-5 )
                                   + a11m4*f( i   , j   , k-4 )
                                   + a11m3*f( i   , j   , k-3 )
                                   + a11m2*f( i   , j   , k-2 )
                                   + a11m1*f( i   , j   , k-1 )
                                   + a1100*f( i   , j   , k   )
                                   + a11p1*f( i   , j   , k+1 )
                                   + a11p2*f( i   , j   , k+2 )
                                   + a11p3*f( i   , j   , k+3 )
                                   + a11p4*f( i   , j   , k+4 )
                                   + a11p5*f( i   , j   , k+5 ) )*scale ;
      }
    };

    struct dfdx_left_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdx_left_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,NH,0,0>(n);

        if(i==NH+5)      df(l) = (   a09m5*f( i-5 , j   , k   )
                                   + a09m4*f( i-4 , j   , k   )
                                   + a09m3*f( i-3 , j   , k   )
                                   + a09m2*f( i-2 , j   , k   )
                                   + a09m1*f( i-1 , j   , k   )
                                   + a0900*f( i   , j   , k   )
                                   + a09p1*f( i+1 , j   , k   )
                                   + a09p2*f( i+2 , j   , k   )
                                   + a09p3*f( i+3 , j   , k   )
                                   + a09p4*f( i+4 , j   , k   ) )*scale ;

        if(i==NH+4)      df(l) = (   a07m4*f( i-4 , j   , k   )
                                   + a07m3*f( i-3 , j   , k   )
                                   + a07m2*f( i-2 , j   , k   )
                                   + a07m1*f( i-1 , j   , k   )
                                   + a0700*f( i   , j   , k   )
                                   + a07p1*f( i+1 , j   , k   )
                                   + a07p2*f( i+2 , j   , k   )
                                   + a07p3*f( i+3 , j   , k   ) )*scale;

        if(i==NH+3)      df(l) = (   a05m3*f( i-3 , j   , k   )
                                   + a05m2*f( i-2 , j   , k   )
                                   + a05m1*f( i-1 , j   , k   )
                                   + a0500*f( i   , j   , k   )
                                   + a05p1*f( i+1 , j   , k   )
                                   + a05p2*f( i+2 , j   , k   ) )*scale ;

        if(i==NH+2)      df(l) = (   a03m2*f( i-2 , j   , k   )
                                   + a03m1*f( i-1 , j   , k   )
                                   + a0300*f( i   , j   , k   )
                                   + a03p1*f( i+1 , j   , k   ) )*scale ;

        if(i==NH+1)      df(l) = (   a01m1*f( i-1 , j   , k   )
                                   + a0100*f( i   , j   , k   ) )*scale ;

        if(i==NH+0)      df(l) = 0.0                                   ;

      }
    };

    struct dfdx_right_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdx_right_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,NH,0,0>(n);

        if(i==NH+NX-1-4) df(l) = (   a09m5*f( i-5 , j   , k   )
                                   + a09m4*f( i-4 , j   , k   )
                                   + a09m3*f( i-3 , j   , k   )
                                   + a09m2*f( i-2 , j   , k   )
                                   + a09m1*f( i-1 , j   , k   )
                                   + a0900*f( i   , j   , k   )
                                   + a09p1*f( i+1 , j   , k   )
                                   + a09p2*f( i+2 , j   , k   )
                                   + a09p3*f( i+3 , j   , k   )
                                   + a09p4*f( i+4 , j   , k   ) )*scale ;

        if(i==NH+NX-1-3) df(l) = (   a07m4*f( i-4 , j   , k   )
                                   + a07m3*f( i-3 , j   , k   )
                                   + a07m2*f( i-2 , j   , k   )
                                   + a07m1*f( i-1 , j   , k   )
                                   + a0700*f( i   , j   , k   )
                                   + a07p1*f( i+1 , j   , k   )
                                   + a07p2*f( i+2 , j   , k   )
                                   + a07p3*f( i+3 , j   , k   ) )*scale;

        if(i==NH+NX-1-2) df(l) = (   a05m3*f( i-3 , j  , k   )
                                   + a05m2*f( i-2 , j  , k   )
                                   + a05m1*f( i-1 , j  , k   )
                                   + a0500*f( i   , j  , k   )
                                   + a05p1*f( i+1 , j  , k   )
                                   + a05p2*f( i+2 , j  , k   ) )*scale ;

        if(i==NH+NX-1-1) df(l) = (   a03m2*f( i-2 , j  , k   )
                                   + a03m1*f( i-1 , j  , k   )  
                                   + a0300*f( i   , j  , k   )
                                   + a03p1*f( i+1 , j  , k   ) )*scale ;

        if(i==NH+NX-1  ) df(l) = (   a01m1*f( i-1 , j  , k   )
                                   + a0100*f( i   , j  , k   ) )*scale ; 

      }                  
    };                   

    struct dfdy_left_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdy_left_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,NH,0>(n);

        if(j==NH+5)      df(l) = (   a09m5*f( i   , j-5 , k   )
                                   + a09m4*f( i   , j-4 , k   )
                                   + a09m3*f( i   , j-3 , k   )
                                   + a09m2*f( i   , j-2 , k   )
                                   + a09m1*f( i   , j-1 , k   )
                                   + a0900*f( i   , j   , k   )
                                   + a09p1*f( i   , j+1 , k   )
                                   + a09p2*f( i   , j+2 , k   )
                                   + a09p3*f( i   , j+3 , k   )
                                   + a09p4*f( i   , j+4 , k   ) )*scale ;

        if(j==NH+4)      df(l) = (   a07m4*f( i   , j-4 , k   )
                                   + a07m3*f( i   , j-3 , k   )
                                   + a07m2*f( i   , j-2 , k   )
                                   + a07m1*f( i   , j-1 , k   )
                                   + a0700*f( i   , j   , k   )
                                   + a07p1*f( i   , j+1 , k   )
                                   + a07p2*f( i   , j+2 , k   )
                                   + a07p3*f( i   , j+3 , k   ) )*scale;

        if(j==NH+3)      df(l) = (   a05m3*f( i   , j-3 , k   )
                                   + a05m2*f( i   , j-2 , k   )
                                   + a05m1*f( i   , j-1 , k   )
                                   + a0500*f( i   , j   , k   )
                                   + a05p1*f( i   , j+1 , k   )
                                   + a05p2*f( i   , j+2 , k   ) )*scale ;

        if(j==NH+2)      df(l) = (   a03m2*f( i   , j-2 , k   )
                                   + a03m1*f( i   , j-1 , k   )
                                   + a0300*f( i   , j   , k   )
                                   + a03p1*f( i   , j+1 , k   ) )*scale ;

        if(j==NH+1)      df(l) = (   a01m1*f( i   , j-1 , k   )
                                   + a0100*f( i   , j   , k   ) )*scale ;

        if(j==NH+0)      df(l) = 0.0                                   ;

      }
    };

    struct dfdy_right_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdy_right_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,NH,0>(n);

        if(j==NH+NY-1-4) df(l) = (   a09m5*f( i   , j-5 , k   )
                                   + a09m4*f( i   , j-4 , k   )
                                   + a09m3*f( i   , j-3 , k   )
                                   + a09m2*f( i   , j-2 , k   )
                                   + a09m1*f( i   , j-1 , k   )
                                   + a0900*f( i   , j   , k   )
                                   + a09p1*f( i   , j+1 , k   )
                                   + a09p2*f( i   , j+2 , k   )
                                   + a09p3*f( i   , j+3 , k   )
                                   + a09p4*f( i   , j+4 , k   ) )*scale ;

        if(j==NH+NY-1-3) df(l) = (   a07m4*f( i   , j-4 , k   )
                                   + a07m3*f( i   , j-3 , k   )
                                   + a07m2*f( i   , j-2 , k   )
                                   + a07m1*f( i   , j-1 , k   )
                                   + a0700*f( i   , j   , k   )
                                   + a07p1*f( i   , j+1 , k   )
                                   + a07p2*f( i   , j+2 , k   )
                                   + a07p3*f( i   , j+3 , k   ) )*scale;

        if(j==NH+NY-1-2) df(l) = (   a05m3*f( i   , j-3 , k   )
                                   + a05m2*f( i   , j-2 , k   )
                                   + a05m1*f( i   , j-1 , k   )
                                   + a0500*f( i   , j   , k   )
                                   + a05p1*f( i   , j+1 , k   )
                                   + a05p2*f( i   , j+2 , k   ) )*scale ;

        if(j==NH+NY-1-1) df(l) = (   a03m2*f( i   , j-2 , k   )
                                   + a03m1*f( i   , j-1 , k   )  
                                   + a0300*f( i   , j   , k   )
                                   + a03p1*f( i   , j+1 , k   ) )*scale ;

        if(j==NH+NY-1  ) df(l) = (   a01m1*f( i   , j-1 , k   )
                                   + a0100*f( i   , j   , k   ) )*scale ; 

      }
    };

    struct dfdz_left_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdz_left_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,0,NH>(n);

        if(k==NH+5)      df(l) = (   a09m5*f( i   , j   , k-5 )
                                   + a09m4*f( i   , j   , k-4 )
                                   + a09m3*f( i   , j   , k-3 )
                                   + a09m2*f( i   , j   , k-2 )
                                   + a09m1*f( i   , j   , k-1 )
                                   + a0900*f( i   , j   , k   )
                                   + a09p1*f( i   , j   , k+1 )
                                   + a09p2*f( i   , j   , k+2 )
                                   + a09p3*f( i   , j   , k+3 )
                                   + a09p4*f( i   , j   , k+4 ) )*scale ;

        if(k==NH+4)      df(l) = (   a07m4*f( i   , j   , k-4 )
                                   + a07m3*f( i   , j   , k-3 )
                                   + a07m2*f( i   , j   , k-2 )
                                   + a07m1*f( i   , j   , k-1 )
                                   + a0700*f( i   , j   , k   )
                                   + a07p1*f( i   , j   , k+1 )
                                   + a07p2*f( i   , j   , k+2 )
                                   + a07p3*f( i   , j   , k+3 ) )*scale;

        if(k==NH+3)      df(l) = (   a05m3*f( i   , j   , k-3 )
                                   + a05m2*f( i   , j   , k-2 )
                                   + a05m1*f( i   , j   , k-1 )
                                   + a0500*f( i   , j   , k   )
                                   + a05p1*f( i   , j   , k+1 )
                                   + a05p2*f( i   , j   , k+2 ) )*scale ;
                                                             
        if(k==NH+2)      df(l) = (   a03m2*f( i   , j   , k-2 )
                                   + a03m1*f( i   , j   , k-1 )
                                   + a0300*f( i   , j   , k   )
                                   + a03p1*f( i   , j   , k+1 ) )*scale ;
                                                             
        if(k==NH+1)      df(l) = (   a01m1*f( i   , j   , k-1 )
                                   + a0100*f( i   , j   , k   ) )*scale ;

        if(k==NH+0)      df(l) = 0.0                                   ;

      }
    };

    struct dfdz_right_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdz_right_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,0,NH>(n);

        if(k==NH+NZ-1-4) df(l) = (   a09m5*f( i   , j   , k-5 )
                                   + a09m4*f( i   , j   , k-4 )
                                   + a09m3*f( i   , j   , k-3 )
                                   + a09m2*f( i   , j   , k-2 )
                                   + a09m1*f( i   , j   , k-1 )
                                   + a0900*f( i   , j   , k   )
                                   + a09p1*f( i   , j   , k+1 )
                                   + a09p2*f( i   , j   , k+2 )
                                   + a09p3*f( i   , j   , k+3 )
                                   + a09p4*f( i   , j   , k+4 ) )*scale ;

        if(k==NH+NZ-1-3) df(l) = (   a07m4*f( i   , j   , k-4 )
                                   + a07m3*f( i   , j   , k-3 )
                                   + a07m2*f( i   , j   , k-2 )
                                   + a07m1*f( i   , j   , k-1 )
                                   + a0700*f( i   , j   , k   )
                                   + a07p1*f( i   , j   , k+1 )
                                   + a07p2*f( i   , j   , k+2 )
                                   + a07p3*f( i   , j   , k+3 ) )*scale;

        if(k==NH+NZ-1-2) df(l) = (   a05m3*f( i   , j   , k-3 )
                                   + a05m2*f( i   , j   , k-2 )
                                   + a05m1*f( i   , j   , k-1 )
                                   + a0500*f( i   , j   , k   )
                                   + a05p1*f( i   , j   , k+1 )
                                   + a05p2*f( i   , j   , k+2 ) )*scale ;
                                                             
        if(k==NH+NZ-1-1) df(l) = (   a03m2*f( i   , j   , k-2 )
                                   + a03m1*f( i   , j   , k-1 )  
                                   + a0300*f( i   , j   , k   )
                                   + a03p1*f( i   , j   , k+1 ) )*scale ;
                                                             
        if(k==NH+NZ-1  ) df(l) = (   a01m1*f( i   , j   , k-1 )
                                   + a0100*f( i   , j   , k   ) )*scale ; 

      }
    };
};

// ------------- (UC11+) op ---------------
template<int NX, int NY, int NZ>
class HOUC11P {
  public:
    static const int NH=6;

  private:
    typedef typename Yarn::StridedScalarFieldType         Field1DVarType;
    typedef typename Tulle<NX,NY,NZ>::StridedFieldVarType StridedFieldVarType;

    // 11th order coefficients
    static constexpr double a11m6 =     1. / 2772. ;
    static constexpr double a11m5 = -   1. /  210. ;
    static constexpr double a11m4 =     5. /  168. ;
    static constexpr double a11m3 = -   5. /   42. ;
    static constexpr double a11m2 =     5. /   14. ;
    static constexpr double a11m1 = -   1. /    1. ;
    static constexpr double a1100 =     1. /    6. ;
    static constexpr double a11p1 =     5. /    7. ;
    static constexpr double a11p2 = -   5. /   28. ;
    static constexpr double a11p3 =     5. /  126. ;
    static constexpr double a11p4 = -  47. / 9240. ;
    static constexpr double a11p5 = -   1. / 2310. ;

    // 9th order coefficients
    static constexpr double a09m5 = -   1. / 630. ;
    static constexpr double a09m4 =     1. /  56. ;
    static constexpr double a09m3 = -   2. /  21. ;
    static constexpr double a09m2 =     1. /   3. ;
    static constexpr double a09m1 = -   1. /   1. ;
    static constexpr double a0900 =     1. /   5. ;
    static constexpr double a09p1 =     2. /   3. ;
    static constexpr double a09p2 = -   1. /   7. ;
    static constexpr double a09p3 =     1. /   42 ;
    static constexpr double a09p4 = -   1. / 504. ;

    // 7th order coefficients
    static constexpr double a07m4 =     3. / 420. ;
    static constexpr double a07m3 = -  28. / 420. ;
    static constexpr double a07m2 =   126. / 420. ;
    static constexpr double a07m1 = - 420. / 420. ;
    static constexpr double a0700 =   105. / 420. ;
    static constexpr double a07p1 =   252. / 420. ;
    static constexpr double a07p2 = -  42. / 420. ;
    static constexpr double a07p3 =     4. / 420. ;

    // 5th order coefficients
    static constexpr double a05m3 =   - 2. /  60. ;
    static constexpr double a05m2 =    15. /  60. ;
    static constexpr double a05m1 =   -60. /  60. ;
    static constexpr double a0500 =    20. /  60. ;
    static constexpr double a05p1 =    30. /  60. ;
    static constexpr double a05p2 =   - 3. /  60. ;

    // 3rd order coefficients
    static constexpr double a03m2 =     1. /   6. ;
    static constexpr double a03m1 = -   6. /   6. ;
    static constexpr double a0300 =     3. /   6. ;
    static constexpr double a03p1 =     2. /   6. ;

    // 1st order coefficients
    static constexpr double a01m1 = -   1. /   1. ;
    static constexpr double a0100 =     1. /   1. ;

  public: 
    struct dfdx{
      static_assert(NX==1 || NX>12, "HOUC11 requires 12+ points");
      StridedFieldVarType f; 
      Field1DVarType df; 
      double scale; 
      dfdx(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {}; 
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,NH,0,0>(n);
                         df(l) = ( - a11m6*f( i+6 , j   , k   )
                                   - a11m5*f( i+5 , j   , k   )
                                   - a11m4*f( i+4 , j   , k   )
                                   - a11m3*f( i+3 , j   , k   )
                                   - a11m2*f( i+2 , j   , k   )
                                   - a11m1*f( i+1 , j   , k   )
                                   - a1100*f( i   , j   , k   )
                                   - a11p1*f( i-1 , j   , k   )
                                   - a11p2*f( i-2 , j   , k   )
                                   - a11p3*f( i-3 , j   , k   )
                                   - a11p4*f( i-4 , j   , k   )
                                   - a11p5*f( i-5 , j   , k   ) )*scale ;
      }
    };

    struct dfdy{
      static_assert(NY==1 || NY>12, "HOUC11 requires 12+ points");
      StridedFieldVarType f; 
      Field1DVarType df; 
      double scale; 
      dfdy(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {}; 
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,NH,0>(n);
                         df(l) = ( - a11m6*f( i   , j+6 , k   )
                                   - a11m5*f( i   , j+5 , k   )
                                   - a11m4*f( i   , j+4 , k   )
                                   - a11m3*f( i   , j+3 , k   )
                                   - a11m2*f( i   , j+2 , k   )
                                   - a11m1*f( i   , j+1 , k   )
                                   - a1100*f( i   , j   , k   )
                                   - a11p1*f( i   , j-1 , k   )
                                   - a11p2*f( i   , j-2 , k   )
                                   - a11p3*f( i   , j-3 , k   )
                                   - a11p4*f( i   , j-4 , k   )
                                   - a11p5*f( i   , j-5 , k   ) )*scale ;
      }
    };

    struct dfdz{
      static_assert(NZ==1 || NZ>12, "HOUC11 requires 12+ points");
      StridedFieldVarType f; 
      Field1DVarType df; 
      double scale; 
      dfdz(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {}; 
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,0,NH>(n);
                         df(l) = ( - a11m6*f( i   , j   , k+6 )
                                   - a11m5*f( i   , j   , k+5 )
                                   - a11m4*f( i   , j   , k+4 )
                                   - a11m3*f( i   , j   , k+3 )
                                   - a11m2*f( i   , j   , k+2 )
                                   - a11m1*f( i   , j   , k+1 )
                                   - a1100*f( i   , j   , k   )
                                   - a11p1*f( i   , j   , k-1 )
                                   - a11p2*f( i   , j   , k-2 )
                                   - a11p3*f( i   , j   , k-3 )
                                   - a11p4*f( i   , j   , k-4 )
                                   - a11p5*f( i   , j   , k-5 ) )*scale ;
      }
    };

    struct dfdx_right_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdx_right_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,NH,0,0>(n);

        if(i==NH+NX-1-5) df(l) = ( - a09m5*f( i+5 , j   , k   )
                                   - a09m4*f( i+4 , j   , k   )
                                   - a09m3*f( i+3 , j   , k   )
                                   - a09m2*f( i+2 , j   , k   )
                                   - a09m1*f( i+1 , j   , k   )
                                   - a0900*f( i   , j   , k   )
                                   - a09p1*f( i-1 , j   , k   )
                                   - a09p2*f( i-2 , j   , k   )
                                   - a09p3*f( i-3 , j   , k   )
                                   - a09p4*f( i-4 , j   , k   ) )*scale ;

        if(i==NH+NX-1-4) df(l) = ( - a07m4*f( i+4 , j   , k   )
                                   - a07m3*f( i+3 , j   , k   )
                                   - a07m2*f( i+2 , j   , k   )
                                   - a07m1*f( i+1 , j   , k   )
                                   - a0700*f( i   , j   , k   )
                                   - a07p1*f( i-1 , j   , k   )
                                   - a07p2*f( i-2 , j   , k   )
                                   - a07p3*f( i-3 , j   , k   ) )*scale ;

        if(i==NH+NX-1-3) df(l) = ( - a05m3*f( i+3 , j   , k   )
                                   - a05m2*f( i+2 , j   , k   )
                                   - a05m1*f( i+1 , j   , k   )
                                   - a0500*f( i   , j   , k   )
                                   - a05p1*f( i-1 , j   , k   )
                                   - a05p2*f( i-2 , j   , k   ) )*scale ;

        if(i==NH+NX-1-2) df(l) = ( - a03m2*f( i+2 , j   , k   )
                                   - a03m1*f( i+1 , j   , k   )
                                   - a0300*f( i   , j   , k   )
                                   - a03p1*f( i-1 , j   , k   ) )*scale ;

        if(i==NH+NX-1-1) df(l) = ( - a01m1*f( i+1 , j   , k   )
                                   - a0100*f( i   , j   , k   ) )*scale ;

        if(i==NH+NX-1  ) df(l) = 0.0                                    ;

      }
    };

    struct dfdx_left_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdx_left_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,NH,0,0>(n);

        if(i==NH+4     ) df(l) = ( - a09m5*f( i+5 , j   , k   )
                                   - a09m4*f( i+4 , j   , k   )
                                   - a09m3*f( i+3 , j   , k   )
                                   - a09m2*f( i+2 , j   , k   )
                                   - a09m1*f( i+1 , j   , k   )
                                   - a0900*f( i   , j   , k   )
                                   - a09p1*f( i-1 , j   , k   )
                                   - a09p2*f( i-2 , j   , k   )
                                   - a09p3*f( i-3 , j   , k   )
                                   - a09p4*f( i-4 , j   , k   ) )*scale ;

        if(i==NH+3     ) df(l) = ( - a07m4*f( i+4 , j   , k   )
                                   - a07m3*f( i+3 , j   , k   )
                                   - a07m2*f( i+2 , j   , k   )
                                   - a07m1*f( i+1 , j   , k   )
                                   - a0700*f( i   , j   , k   )
                                   - a07p1*f( i-1 , j   , k   )
                                   - a07p2*f( i-2 , j   , k   )
                                   - a07p3*f( i-3 , j   , k   ) )*scale ;

        if(i==NH+2     ) df(l) = ( - a05m3*f( i+3 , j  , k   )
                                   - a05m2*f( i+2 , j  , k   )
                                   - a05m1*f( i+1 , j  , k   )
                                   - a0500*f( i   , j  , k   )
                                   - a05p1*f( i-1 , j  , k   )
                                   - a05p2*f( i-2 , j  , k   ) )*scale ;

        if(i==NH+1     ) df(l) = ( - a03m2*f( i+2 , j  , k   )
                                   - a03m1*f( i+1 , j  , k   )  
                                   - a0300*f( i   , j  , k   )
                                   - a03p1*f( i-1 , j  , k   ) )*scale ;

        if(i==NH+0     ) df(l) = ( - a01m1*f( i+1 , j  , k   )
                                   - a0100*f( i   , j  , k   ) )*scale ; 

      }                  
    };                   

    struct dfdy_right_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdy_right_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,NH,0>(n);

        if(j==NH+NY-1-5) df(l) = ( - a09m5*f( i   , j+5 , k   )
                                   - a09m4*f( i   , j+4 , k   )
                                   - a09m3*f( i   , j+3 , k   )
                                   - a09m2*f( i   , j+2 , k   )
                                   - a09m1*f( i   , j+1 , k   )
                                   - a0900*f( i   , j   , k   )
                                   - a09p1*f( i   , j-1 , k   )
                                   - a09p2*f( i   , j-2 , k   )
                                   - a09p3*f( i   , j-3 , k   )
                                   - a09p4*f( i   , j-4 , k   ) )*scale ;

        if(j==NH+NY-1-4) df(l) = ( - a07m4*f( i   , j+4 , k   )
                                   - a07m3*f( i   , j+3 , k   )
                                   - a07m2*f( i   , j+2 , k   )
                                   - a07m1*f( i   , j+1 , k   )
                                   - a0700*f( i   , j   , k   )
                                   - a07p1*f( i   , j-1 , k   )
                                   - a07p2*f( i   , j-2 , k   )
                                   - a07p3*f( i   , j-3 , k   ) )*scale ;

        if(j==NH+NY-1-3) df(l) = ( - a05m3*f( i   , j+3 , k   )
                                   - a05m2*f( i   , j+2 , k   )
                                   - a05m1*f( i   , j+1 , k   )
                                   - a0500*f( i   , j   , k   )
                                   - a05p1*f( i   , j-1 , k   )
                                   - a05p2*f( i   , j-2 , k   ) )*scale ;

        if(j==NH+NY-1-2) df(l) = ( - a03m2*f( i   , j+2 , k   )
                                   - a03m1*f( i   , j+1 , k   )
                                   - a0300*f( i   , j   , k   )
                                   - a03p1*f( i   , j-1 , k   ) )*scale ;

        if(j==NH+NY-1-1) df(l) = ( - a01m1*f( i   , j+1 , k   )
                                   - a0100*f( i   , j   , k   ) )*scale ;

        if(j==NH+NY-1-0) df(l) = 0.0                                    ;
      }
    };

    struct dfdy_left_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdy_left_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,NH,0>(n);

        if(j==NH+4     ) df(l) = ( - a09m5*f( i   , j+5 , k   )
                                   - a09m4*f( i   , j+4 , k   )
                                   - a09m3*f( i   , j+3 , k   )
                                   - a09m2*f( i   , j+2 , k   )
                                   - a09m1*f( i   , j+1 , k   )
                                   - a0900*f( i   , j   , k   )
                                   - a09p1*f( i   , j-1 , k   )
                                   - a09p2*f( i   , j-2 , k   )
                                   - a09p3*f( i   , j-3 , k   )
                                   - a09p4*f( i   , j-4 , k   ) )*scale ;

        if(j==NH+3     ) df(l) = ( - a07m4*f( i   , j+4 , k   )
                                   - a07m3*f( i   , j+3 , k   )
                                   - a07m2*f( i   , j+2 , k   )
                                   - a07m1*f( i   , j+1 , k   )
                                   - a0700*f( i   , j   , k   )
                                   - a07p1*f( i   , j-1 , k   )
                                   - a07p2*f( i   , j-2 , k   )
                                   - a07p3*f( i   , j-3 , k   ) )*scale ;

        if(j==NH+2     ) df(l) = ( - a05m3*f( i   , j+3 , k   )
                                   - a05m2*f( i   , j+2 , k   )
                                   - a05m1*f( i   , j+1 , k   )
                                   - a0500*f( i   , j   , k   )
                                   - a05p1*f( i   , j-1 , k   )
                                   - a05p2*f( i   , j-2 , k   ) )*scale ;

        if(j==NH+1     ) df(l) = ( - a03m2*f( i   , j+2 , k   )
                                   - a03m1*f( i   , j+1 , k   )  
                                   - a0300*f( i   , j   , k   )
                                   - a03p1*f( i   , j-1 , k   ) )*scale ;

        if(j==NH+0     ) df(l) = ( - a01m1*f( i   , j+1 , k   )
                                   - a0100*f( i   , j   , k   ) )*scale ; 

      }
    };

    struct dfdz_right_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdz_right_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,0,NH>(n);

        if(k==NH+NZ-1-5) df(l) = ( - a09m5*f( i   , j   , k+5 )
                                   - a09m4*f( i   , j   , k+4 )
                                   - a09m3*f( i   , j   , k+3 )
                                   - a09m2*f( i   , j   , k+2 )
                                   - a09m1*f( i   , j   , k+1 )
                                   - a0900*f( i   , j   , k   )
                                   - a09p1*f( i   , j   , k-1 )
                                   - a09p2*f( i   , j   , k-2 )
                                   - a09p3*f( i   , j   , k-3 )
                                   - a09p4*f( i   , j   , k-4 ) )*scale ;

        if(k==NH+NZ-1-4) df(l) = ( - a07m4*f( i   , j   , k+4 )
                                   - a07m3*f( i   , j   , k+3 )
                                   - a07m2*f( i   , j   , k+2 )
                                   - a07m1*f( i   , j   , k+1 )
                                   - a0700*f( i   , j   , k   )
                                   - a07p1*f( i   , j   , k-1 )
                                   - a07p2*f( i   , j   , k-2 )
                                   - a07p3*f( i   , j   , k-3 ) )*scale ;

        if(k==NH+NZ-1-3) df(l) = ( - a05m3*f( i   , j   , k+3 )
                                   - a05m2*f( i   , j   , k+2 )
                                   - a05m1*f( i   , j   , k+1 )
                                   - a0500*f( i   , j   , k   )
                                   - a05p1*f( i   , j   , k-1 )
                                   - a05p2*f( i   , j   , k-2 ) )*scale ;

        if(k==NH+NZ-1-2) df(l) = ( - a03m2*f( i   , j   , k+2 )
                                   - a03m1*f( i   , j   , k+1 )
                                   - a0300*f( i   , j   , k   )
                                   - a03p1*f( i   , j   , k-1 ) )*scale ;

        if(k==NH+NZ-1-1) df(l) = ( - a01m1*f( i   , j   , k+1 )
                                   - a0100*f( i   , j   , k   ) )*scale ;

        if(k==NH+NZ-1-0) df(l) = 0.0                                    ;

      }
    };

    struct dfdz_left_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdz_left_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,0,NH>(n);

        if(k==NH+4     ) df(l) = ( - a09m5*f( i   , j   , k+5 )
                                   - a09m4*f( i   , j   , k+4 )
                                   - a09m3*f( i   , j   , k+3 )
                                   - a09m2*f( i   , j   , k+2 )
                                   - a09m1*f( i   , j   , k+1 )
                                   - a0900*f( i   , j   , k   )
                                   - a09p1*f( i   , j   , k-1 )
                                   - a09p2*f( i   , j   , k-2 )
                                   - a09p3*f( i   , j   , k-3 )
                                   - a09p4*f( i   , j   , k-4 ) )*scale ;

        if(k==NH+3     ) df(l) = ( - a07m4*f( i   , j   , k+4 )
                                   - a07m3*f( i   , j   , k+3 )
                                   - a07m2*f( i   , j   , k+2 )
                                   - a07m1*f( i   , j   , k+1 )
                                   - a0700*f( i   , j   , k   )
                                   - a07p1*f( i   , j   , k-1 )
                                   - a07p2*f( i   , j   , k-2 )
                                   - a07p3*f( i   , j   , k-3 ) )*scale ;

        if(k==NH+2     ) df(l) = ( - a05m3*f( i   , j   , k+3 )
                                   - a05m2*f( i   , j   , k+2 )
                                   - a05m1*f( i   , j   , k+1 )
                                   - a0500*f( i   , j   , k   )
                                   - a05p1*f( i   , j   , k-1 )
                                   - a05p2*f( i   , j   , k-2 ) )*scale ;

        if(k==NH+1     ) df(l) = ( - a03m2*f( i   , j   , k+2 )
                                   - a03m1*f( i   , j   , k+1 )  
                                   - a0300*f( i   , j   , k   )
                                   - a03p1*f( i   , j   , k-1 ) )*scale ;

        if(k==NH+0     ) df(l) = ( - a01m1*f( i   , j   , k+1 )
                                   - a0100*f( i   , j   , k   ) )*scale ; 

      }
    };
};

#endif
