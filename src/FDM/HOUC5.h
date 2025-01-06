#ifndef HOUC5_H
#define HOUC5_H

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
//                                         5th ORDER UPSTREAM CENTRAL OPERATOR                                      //
//                                         Reduced order near domain boundary                                       //
//                                                                                                                  //
// ################################################################################################################ //

template<int NX, int NY, int NZ>
class HOUC5M {
  public:
    static const int NH=3;

  private:
    typedef typename Yarn::StridedScalarFieldType         Field1DVarType;
    typedef typename Tulle<NX,NY,NZ>::StridedFieldVarType StridedFieldVarType;

    // 5th order coefficients
    static constexpr double a5p1 =  30. / 60.;
    static constexpr double a5p2 = - 3. / 60.;
    static constexpr double a50  =  20. / 60.;
    static constexpr double a5m1 = -60. / 60.;
    static constexpr double a5m2 =  15. / 60.;
    static constexpr double a5m3 = - 2. / 60.;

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
      static_assert(NX==1 || NX>6, "HOUC5 requires 6+ points");
      StridedFieldVarType f; 
      Field1DVarType df; 
      double scale; 
      dfdx(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {}; 
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,NH,0,0>(n);
        df(l) = (   a5m3*f( i-3, j  , k   )
                  + a5m2*f( i-2, j  , k   )
                  + a5m1*f( i-1, j  , k   )
                  + a50 *f( i  , j  , k   )
                  + a5p1*f( i+1, j  , k   )
                  + a5p2*f( i+2, j  , k   ) )*scale ;
      }
    };

    struct dfdy{
      static_assert(NY==1 || NY>6, "HOUC5 requires 6+ points");
      StridedFieldVarType f; 
      Field1DVarType df; 
      double scale; 
      dfdy(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {}; 
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,NH,0>(n);
        df(l) = (   a5m3*f( i  , j-3, k   )
                  + a5m2*f( i  , j-2, k   )
                  + a5m1*f( i  , j-1, k   )
                  + a50 *f( i  , j  , k   )
                  + a5p1*f( i  , j+1, k   )
                  + a5p2*f( i  , j+2, k   ) )*scale ;
      }
    };

    struct dfdz{
      static_assert(NZ==1 || NZ>6, "HOUC5 requires 6+ points");
      StridedFieldVarType f; 
      Field1DVarType df; 
      double scale; 
      dfdz(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {}; 
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,0,NH>(n);
        df(l) = (   a5m3*f( i  , j  , k-3 )
                  + a5m2*f( i  , j  , k-2 )
                  + a5m1*f( i  , j  , k-1 )
                  + a50 *f( i  , j  , k   )
                  + a5p1*f( i  , j  , k+1 )
                  + a5p2*f( i  , j  , k+2 ) )*scale ;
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

        if(i==NH+2)      df(l) = (   a3m2*f( i-2 , j   , k   )
                                   + a3m1*f( i-1 , j   , k   )
                                   + a30 *f( i   , j   , k   )
                                   + a3p1*f( i+1 , j   , k   ) )*scale ;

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

        if(i==NH+NX-1-1) df(l) = (   a3m2*f( i-2 , j  , k   )
                                   + a3m1*f( i-1 , j  , k   )  
                                   + a30 *f( i   , j  , k   )
                                   + a3p1*f( i+1 , j  , k   ) )*scale ;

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

        if(j==NH+2)      df(l) = (   a3m2*f( i   , j-2 , k   )
                                   + a3m1*f( i   , j-1 , k   )
                                   + a30 *f( i   , j   , k   )
                                   + a3p1*f( i   , j+1 , k   ) )*scale ;
                                                   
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

        if(j==NH+NY-1-1) df(l) = (   a3m2*f( i   , j-2 , k   )
                                   + a3m1*f( i   , j-1 , k   )  
                                   + a30 *f( i   , j   , k   )
                                   + a3p1*f( i   , j+1 , k   ) )*scale ;
                                                  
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

        if(k==NH+2)      df(l) = (   a3m2*f( i   , j   , k-2 )
                                   + a3m1*f( i   , j   , k-1 )
                                   + a30 *f( i   , j   , k   )
                                   + a3p1*f( i   , j   , k+1 ) )*scale ;
                                                        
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

        if(k==NH+NZ-1-1) df(l) = (   a3m2*f( i   , j   , k-2 )
                                   + a3m1*f( i   , j   , k-1 )  
                                   + a30 *f( i   , j   , k   )
                                   + a3p1*f( i   , j   , k+1 ) )*scale ;
                                                        
        if(k==NH+NZ-1  ) df(l) = (   a1m1*f( i   , j   , k-1 )
                                   + a10 *f( i   , j   , k   ) )*scale ; 

      }
    };
};

template<int NX, int NY, int NZ>
class HOUC5P {
  public:
    static const int NH=3;

  private:
    typedef typename Yarn::StridedScalarFieldType         Field1DVarType;
    typedef typename Tulle<NX,NY,NZ>::StridedFieldVarType StridedFieldVarType;

    // 5th order coefficients
    static constexpr double a5p1 =  30. / 60.;
    static constexpr double a5p2 = - 3. / 60.;
    static constexpr double a50  =  20. / 60.;
    static constexpr double a5m1 = -60. / 60.;
    static constexpr double a5m2 =  15. / 60.;
    static constexpr double a5m3 = - 2. / 60.;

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
      static_assert(NX==1 || NX>6, "HOUC5 requires 6+ points");
      StridedFieldVarType f; 
      Field1DVarType df; 
      double scale; 
      dfdx(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {}; 
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,NH,0,0>(n);
        df(l) = ( - a5m3*f( i+3, j  , k   )
                  - a5m2*f( i+2, j  , k   )
                  - a5m1*f( i+1, j  , k   )
                  - a50 *f( i  , j  , k   )
                  - a5p1*f( i-1, j  , k   )
                  - a5p2*f( i-2, j  , k   ) )*scale ;
      }
    };

    struct dfdy{
      static_assert(NY==1 || NY>6, "HOUC5 requires 6+ points");
      StridedFieldVarType f; 
      Field1DVarType df; 
      double scale; 
      dfdy(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {}; 
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,NH,0>(n);
        df(l) = ( - a5m3*f( i  , j+3, k   )
                  - a5m2*f( i  , j+2, k   )
                  - a5m1*f( i  , j+1, k   )
                  - a50 *f( i  , j  , k   )
                  - a5p1*f( i  , j-1, k   )
                  - a5p2*f( i  , j-2, k   ) )*scale ;
      }
    };

    struct dfdz{
      static_assert(NZ==1 || NZ>6, "HOUC5 requires 6+ points");
      StridedFieldVarType f; 
      Field1DVarType df; 
      double scale; 
      dfdz(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {}; 
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,0,NH>(n);
        df(l) = ( - a5m3*f( i  , j  , k+3 )
                  - a5m2*f( i  , j  , k+2 )
                  - a5m1*f( i  , j  , k+1 )
                  - a50 *f( i  , j  , k   )
                  - a5p1*f( i  , j  , k-1 )
                  - a5p2*f( i  , j  , k-2 ) )*scale ;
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

        if(i==NH+1)      df(l) = ( - a3m2*f( i+2 , j  , k   )
                                   - a3m1*f( i+1 , j  , k   )  
                                   - a30 *f( i   , j  , k   )
                                   - a3p1*f( i-1 , j  , k   ) )*scale ;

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

        if(i==NH+NX-1-2) df(l) = ( - a3m2*f( i+2 , j   , k   )
                                   - a3m1*f( i+1 , j   , k   )
                                   - a30 *f( i   , j   , k   )
                                   - a3p1*f( i-1 , j   , k   ) )*scale ;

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

        if(j==NH+1)      df(l) = ( - a3m2*f( i   , j+2 , k   )
                                   - a3m1*f( i   , j+1 , k   )  
                                   - a30 *f( i   , j   , k   )
                                   - a3p1*f( i   , j-1 , k   ) )*scale ;
                                                      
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

        if(j==NH+NY-1-2) df(l) = ( - a3m2*f( i   , j+2 , k   )
                                   - a3m1*f( i   , j+1 , k   )
                                   - a30 *f( i   , j   , k   )
                                   - a3p1*f( i   , j-1 , k   ) )*scale ;
                                                       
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

        if(k==NH+1)      df(l) = ( - a3m2*f( i   , j   , k+2 )
                                   - a3m1*f( i   , j   , k+1 )  
                                   - a30 *f( i   , j   , k   )
                                   - a3p1*f( i   , j   , k-1 ) )*scale ;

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

        if(k==NH+NZ-1-2) df(l) = ( - a3m2*f( i   , j   , k+2 )
                                   - a3m1*f( i   , j   , k+1 )
                                   - a30 *f( i   , j   , k   )
                                   - a3p1*f( i   , j   , k-1 ) )*scale ;

        if(k==NH+NZ-1-1) df(l) = ( - a1m1*f( i   , j   , k+1 )
                                   - a10 *f( i   , j   , k   ) )*scale ;

        if(k==NH+NZ-1-0) df(l) =     0.0                               ;

      }
    };
};

#endif
