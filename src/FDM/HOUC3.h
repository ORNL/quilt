#ifndef HOUC3_H
#define HOUC3_H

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
//                                         3th ORDER UPSTREAM CENTRAL OPERATOR                                      //
//                                         Reduced order near domain boundary                                       //
//                                                                                                                  //
// ################################################################################################################ //

template<int NX, int NY, int NZ>
class HOUC3M {
  public:
    static const int NH=2;

  private:
    typedef typename Yarn::StridedScalarFieldType         Field1DVarType;
    typedef typename Tulle<NX,NY,NZ>::StridedFieldVarType StridedFieldVarType;

    // 3rd order coefficients
    static constexpr double a3p1 =   2. /  6.;
    static constexpr double a30  =   3. /  6.;
    static constexpr double a3m1 = - 6. /  6.;
    static constexpr double a3m2 =   1. /  6.;

    // 1st order coefficients
    static constexpr double a10  =   1. /  1.;
    static constexpr double a1m1 = - 1. /  1.;

  public: 
    struct dfdx{
      static_assert(NX==1 || NX>4, "HOUC3 requires 4+ points");
      StridedFieldVarType f; 
      Field1DVarType df; 
      double scale; 
      dfdx(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {}; 
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,NH,0,0>(n);
        df(l) = (   a3m2*f( i-2, j  , k   )
                  + a3m1*f( i-1, j  , k   )
                  + a30 *f( i  , j  , k   )
                  + a3p1*f( i+1, j  , k   ) )*scale ;
      }
    };

    struct dfdy{
      static_assert(NY==1 || NY>4, "HOUC3 requires 4+ points");
      StridedFieldVarType f; 
      Field1DVarType df; 
      double scale; 
      dfdy(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {}; 
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,NH,0>(n);
        df(l) = (   a3m2*f( i  , j-2, k   )
                  + a3m1*f( i  , j-1, k   )
                  + a30 *f( i  , j  , k   )
                  + a3p1*f( i  , j+1, k   ) )*scale ;
      }
    };

    struct dfdz{
      static_assert(NZ==1 || NZ>4, "HOUC3 requires 4+ points");
      StridedFieldVarType f; 
      Field1DVarType df; 
      double scale; 
      dfdz(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {}; 
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,0,NH>(n);
        df(l) = (   a3m2*f( i  , j  , k-2 )
                  + a3m1*f( i  , j  , k-1 )
                  + a30 *f( i  , j  , k   )
                  + a3p1*f( i  , j  , k+1 ) )*scale ;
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

        if(i==NH+1)      df(l) = (   a1m1*f( i-1 , j   , k   )
                                   + a10 *f( i   , j   , k   ) )*scale ;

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

        if(i==NH+NX-1  ) df(l) = (   a1m1*f( i-1 , j  , k   )
                                   + a10 *f( i   , j  , k   ) )*scale ; 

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

        if(j==NH+1)      df(l) = (   a1m1*f( i   , j-1 , k   )
                                   + a10 *f( i   , j   , k   ) )*scale ;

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

        if(j==NH+NY-1  ) df(l) = (   a1m1*f( i   , j-1 , k   )
                                   + a10 *f( i   , j   , k   ) )*scale ; 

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

        if(k==NH+1)      df(l) = (   a1m1*f( i   , j   , k-1 )
                                   + a10 *f( i   , j   , k   ) )*scale ;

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

        if(k==NH+NZ-1  ) df(l) = (   a1m1*f( i   , j   , k-1 )
                                   + a10 *f( i   , j   , k   ) )*scale ; 

      }
    };
};

template<int NX, int NY, int NZ>
class HOUC3P {
  public:
    static const int NH=2;

  private:
    typedef typename Yarn::StridedScalarFieldType         Field1DVarType;
    typedef typename Tulle<NX,NY,NZ>::StridedFieldVarType StridedFieldVarType;

    // 3rd order coefficients
    static constexpr double a3p1 =   2. /  6.;
    static constexpr double a30  =   3. /  6.;
    static constexpr double a3m1 = - 6. /  6.;
    static constexpr double a3m2 =   1. /  6.;

    // 1st order coefficients
    static constexpr double a10  =   1. /  1.;
    static constexpr double a1m1 = - 1. /  1.;

  public: 
    struct dfdx{
      static_assert(NX==1 || NX>4, "HOUC3 requires 4+ points");
      StridedFieldVarType f; 
      Field1DVarType df; 
      double scale; 
      dfdx(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {}; 
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,NH,0,0>(n);
        df(l) = ( - a3m2*f( i+2, j  , k   )
                  - a3m1*f( i+1, j  , k   )
                  - a30 *f( i  , j  , k   )
                  - a3p1*f( i-1, j  , k   ) )*scale ;
      }
    };

    struct dfdy{
      static_assert(NY==1 || NY>4, "HOUC3 requires 4+ points");
      StridedFieldVarType f; 
      Field1DVarType df; 
      double scale; 
      dfdy(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {}; 
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,NH,0>(n);
        df(l) = ( - a3m2*f( i  , j+2, k   )
                  - a3m1*f( i  , j+1, k   )
                  - a30 *f( i  , j  , k   )
                  - a3p1*f( i  , j-1, k   ) )*scale ;
      }
    };

    struct dfdz{
      static_assert(NZ==1 || NZ>4, "HOUC3 requires 4+ points");
      StridedFieldVarType f; 
      Field1DVarType df; 
      double scale; 
      dfdz(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {}; 
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,0,NH>(n);
        df(l) = ( - a3m2*f( i  , j  , k+2 )
                  - a3m1*f( i  , j  , k+1 )
                  - a30 *f( i  , j  , k   )
                  - a3p1*f( i  , j  , k-1 ) )*scale ;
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
        if(i==NH+0)      df(l) = ( - a1m1*f( i+1 , j  , k   )
                                   - a10 *f( i   , j  , k   ) )*scale ; 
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
        if(i==NH+NX-1-1) df(l) = ( - a1m1*f( i+1 , j   , k   )
                                   - a10 *f( i   , j   , k   ) )*scale ;

        if(i==NH+NX-1-0) df(l) =   0.0                                 ;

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
        if(j==NH+0)      df(l) = ( - a1m1*f( i   , j+1 , k   )
                                   - a10 *f( i   , j   , k   ) )*scale ; 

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
        if(j==NH+NY-1-1) df(l) = ( - a1m1*f( i   , j+1 , k   )
                                   - a10 *f( i   , j   , k   ) )*scale ;

        if(j==NH+NY-1-0) df(l) =     0.0                               ;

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
        if(k==NH+0)      df(l) = ( - a1m1*f( i   , j   , k+1 )
                                   - a10 *f( i   , j   , k   ) )*scale ; 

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
        if(k==NH+NZ-1-1) df(l) = ( - a1m1*f( i   , j   , k+1 )
                                   - a10 *f( i   , j   , k   ) )*scale ;

        if(k==NH+NZ-1-0) df(l) =     0.0                               ;

      }
    };
};

#endif
