// Native dense FITQ, gfx1201. The input is Saber's existing A-tiled H32 i8.
// The virtual pack carries original quantized bytes, never a reconstructed W4.
// Each CTA owns 128 adjacent outputs and up to sixteen independent token rows.
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>

namespace dense {
using U = unsigned;
using B = unsigned char;
struct Tile {
    U codec, rot;
    float unit;
    U tile_bytes, streams, scales, out_signs, in_signs;
};
static_assert(sizeof(Tile)==32);

__device__ inline float sign(const B* bits, int i) {
    return (bits[i>>3] >> (i&7)) & 1 ? -1.f : 1.f;
}

// FITQ 256-value ring, four adjacent codes at a time. The coarse stream
// wraps independently from the fine planes, including t3p5's 24-bit window.
__device__ __forceinline__ U unpack(const U *w, U codec, U t) {
    constexpr U a[4]={0xA4B0A0D3u,0x56A38BFBu,0x67BC822Du,0xED744423u};
    constexpr U b[4]={0xCA260199u,0xE0A3BAE7u,0x30541CA5u,0x6764AA37u};
    const U bits=codec==3?6:8;
    const U word_count=bits*2;
    const U pos=((t+61)&63)*bits;
    const U i=pos>>5;
    const unsigned long long window=((unsigned long long)w[i]<<32)|w[(i+1)%word_count];
    const U x=U(window>>(64-(pos&31)-4*bits)) & (codec==3?0xffffffu:~0u);
    const U m=0x0f0f0f0fu, z=x*a[t&3];
    U c=(z&m)+((z>>4)&m);
    if(codec!=3) c+=(x*b[t&3])&m;
    const U *f=w+word_count;
    if(codec<=4) return c+4*((f[t>>2]>>(2*(t&3)))&0x03030303u);
    if(codec==6) return 4*c+3*((f[t>>1]>>(4*(t&1)))&m);
    f+=3*(t>>3);
    const U j=t&7;
    const U fine=j<6 ? ((f[j>>1]>>(3*(j&1)))&0x07070707u)
        : j==6 ? (((f[0]>>6)&0x03030303u)|((f[1]>>4)&0x04040404u))
               : (((f[1]>>7)&0x01010101u)|((f[2]>>5)&0x06060606u));
    return 4*c+7*fine;
}

// All i8 producers use the same 16x16 A-tile order.
__device__ inline int aoffset(int m,int j,int k) {
    return ((m/16)*(k/16)+j/16)*256 + (m%16)*8 + ((j/8)&1)*128 + j%8;
}
using H8 = _Float16 __attribute__((ext_vector_type(8)));
using F8 = float __attribute__((ext_vector_type(8)));

__device__ inline float butterfly(float v, int lane) {
    #pragma unroll
    for(int bit=1;bit<32;bit<<=1) {
        float peer=__shfl_xor(v,bit);
        v=(lane&bit)?peer-v:v+peer;
    }
    return v*0x1.6a09e6p-3f;
}

// One wave transforms a row of A. First invert the i8 producer's H32,
// then apply the checkpoint's input signs and H128 or H1024 rotation.
// Delay the token scale until after multiplication to keep A in half range.
template<int R>
__device__ __attribute__((noinline)) void prepare(_Float16* a16,const signed char* a,int m,int local,
                               int k0,int K,int width,const B* bits) {
    constexpr int count=R/32;
    const int lane=threadIdx.x&31;
    for(int start=0;start<width;start+=R) {
        float x[count];
        #pragma unroll
        for(int i=0;i<count;i++) {
            int j=k0+start+32*i+lane;
            float v=butterfly(float(a[aoffset(m,j,K)]),lane);
            x[i]=bits?butterfly(v*sign(bits,j),lane):v;
        }
        #pragma unroll
        for(int h=1;h<count;h*=2) {
            #pragma unroll
            for(int i=0;i<count;i++) if((i&h)==0) {
                float l=x[i],r=x[i+h];
                x[i]=l+r;x[i+h]=l-r;
            }
        }
        #pragma unroll
        for(int i=0;i<count;i++)
            a16[aoffset(local,start+32*i+lane,1024)]=_Float16(x[i]*(R==1024?0x1.6a09e6p-3f:R==128?0.5f:1.f));
    }
}

__device__ __forceinline__ H8 weights(const B *w,Tile h,int row,int col,int K) {
    H8 b;
    if(h.codec==0) {
        auto p=reinterpret_cast<const hip_bfloat16*>(w+sizeof(Tile))+row*K+col;
        #pragma unroll
        for(int j=0;j<8;j++) b[j]=_Float16(float(p[j]));
        return b;
    }
    float centre=h.codec==3?21.f:h.codec==4?28.5f:h.codec==5?114.5f:h.codec==6?112.5f:128.f;
    #pragma unroll
    for(int i=0;i<2;i++) {
        U q;
        if(h.codec==8)
            q=*reinterpret_cast<const U*>(w+h.streams+row*K+col+4*i);
        else {
            int tile=(row/16)*(K/16)+col/16;
            q=unpack(reinterpret_cast<const U*>(w+h.streams+tile*h.tile_bytes),
                     h.codec,(row%16)*4+(col%16)/4+i);
        }
        #pragma unroll
        for(int j=0;j<4;j++) b[4*i+j]=_Float16(float((q>>(8*j))&255)-centre);
    }
    return b;
}
}

namespace dense {
union Scratch { _Float16 x[16*1024]; float y[16*128]; };
}

// Specialize the inner loop by the tile's code. No per-fragment codec
// branches or variable ring modulus in the hot path.
template<unsigned C>
__device__ __forceinline__ void linear(dense::Tile h, dense::Scratch& lds,
    const signed char *a, const unsigned char *w, const float *as,
    hip_bfloat16 *out,int M,int N,int K) {
    using namespace dense;

    int tid=threadIdx.x,wave=tid/32,lane=tid%32;
    int base=blockIdx.x*128,m0=blockIdx.y*16,batch=min(16,M-m0);
    int row=wave*16+(lane&15);
    h.codec=C;
    h.tile_bytes=C==3?112:C==4?128:C==5?160:192;
    F8 acc={};
    for(int k0=0;k0<K;k0+=1024) {
        int width=min(1024,K-k0);
        for(int b=wave;b<batch;b+=8) {
            if(!h.codec) prepare<32>(lds.x,a,m0+b,b,k0,K,width,nullptr);
            else if(h.rot==128) prepare<128>(lds.x,a,m0+b,b,k0,K,width,w+h.in_signs);
            else prepare<1024>(lds.x,a,m0+b,b,k0,K,width,w+h.in_signs);
        }
        __syncthreads();
        if(base+row<N) {
            #pragma unroll 2
            for(int j=0;j<width;j+=16) {
                H8 b=weights(w,h,row,k0+j+(lane/16)*8,K);
                H8 x={};
                if((lane&15)<batch) x=reinterpret_cast<const H8*>(lds.x)[(j/16)*32+lane];
                acc=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(x,b,acc);
            }
        }
        __syncthreads();
    }
    float s=h.codec?float(reinterpret_cast<const __half*>(w+h.scales)[row])*h.unit:1.f;
    #pragma unroll
    for(int e=0;e<8;e++) {
        int b=(lane/16)*8+e;
        if(b<batch) lds.y[b*128+row]=acc[e]*s*as[m0+b];
    }
    __syncthreads();
    if(h.codec) {
        for(int d=1;d<128;d*=2) {
            for(int i=tid;i<batch*64;i+=256) {
                int lo=2*i-(i&(d-1));
                float x=lds.y[lo],y=lds.y[lo+d];
                lds.y[lo]=x+y;lds.y[lo+d]=x-y;
            }
            __syncthreads();
        }
    }
    for(int i=tid;i<batch*128;i+=256) {
        int n=base+i%128;
        float v=lds.y[i];
        if(h.codec) v*=sign(w+h.out_signs,i%128)*0x1.6a09e6p-4f;
        if(n<N) out[(m0+i/128)*N+n]=hip_bfloat16(v);
    }
}

extern "C" __global__ __launch_bounds__(256) void dense_fitq_linear(
    const signed char *a,const unsigned char *w,const float *as,const float *,
    hip_bfloat16 *out,int M,int N,int K) {
    __shared__ dense::Scratch scratch;
    const auto h = reinterpret_cast<const dense::Tile*>(w)[blockIdx.x];
    switch (h.codec) {
        case 3: linear<3>(h, scratch, a, w, as, out, M, N, K); break;
        case 4: linear<4>(h, scratch, a, w, as, out, M, N, K); break;
        case 5: linear<5>(h, scratch, a, w, as, out, M, N, K); break;
        case 6: linear<6>(h, scratch, a, w, as, out, M, N, K); break;
        case 8: linear<8>(h, scratch, a, w, as, out, M, N, K); break;
        case 0: linear<0>(h, scratch, a, w, as, out, M, N, K); break;
    }
}
