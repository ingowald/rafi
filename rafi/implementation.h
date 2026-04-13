#pragma once

#include "rafi/rafi.h"
#include "rafi/cuda_check.h"
#include "rafi/mpi_check.h"
#include <cub/cub.cuh>

namespace rafi {

  /*! helper class to set active GPU for the lifetime of this class,
      and restore it to what it was before upon destruction of this
      class */
  struct SetActiveGPU {
    inline SetActiveGPU(int gpuID)
    {
      RAFI_CUDA_CHECK(cudaGetDevice(&savedActiveDeviceID));
      RAFI_CUDA_CHECK(cudaSetDevice(gpuID));
    }
    inline ~SetActiveGPU()
    { RAFI_CUDA_CALL_NOTHROW(SetDevice(savedActiveDeviceID)); }
  private:
    int savedActiveDeviceID = -1;
  };

  inline int divRoundUp(int a, int b) { return (a+b-1)/b; }

  // Returns the number of bits required to represent values in [0, n-1].
  inline int bitsForRange(int n) {
    int bits = 1;
    while ((1 << bits) < n) bits++;
    return bits;
  }

  template<typename ray_t>
  struct RafiImpl : public HostContext<ray_t>
  {
    RafiImpl(MPI_Comm comm, int gpuID);
    ~RafiImpl() override;
    void resizeRayQueues(size_t maxRaysOnAnyRankAtAnyTime) override;
    void clearQueue() override {
      SetActiveGPU forDuration(gpuID);
      cudaMemset(pNumOutgoing,0,sizeof(int));
    }
    void setOutgoingCount(int n) override {
      SetActiveGPU forDuration(gpuID);
      RAFI_CUDA_CALL(Memcpy(pNumOutgoing, &n, sizeof(int), cudaMemcpyHostToDevice));
    }

    DeviceInterface<ray_t> getDeviceInterface() override;
    void preallocateScratch() override;
    ray_t* getIncomingPtr() override { return pRaysIn; }
    ForwardResult forwardRays(bool useCachedBuffers = false) override;

    int       numIncoming  = 0;
    int      *pNumOutgoing = 0;
    ray_t    *pRaysIn      = 0;
    ray_t    *pRaysOut     = 0;
    unsigned *pDestRank    = 0;
    unsigned *pDestRayID   = 0;  // pre-initialised to iota, never written per-ray
    int       numReserved  = 0;
    int       const gpuID;
    int       sortBits     = 1;  // bits needed to represent mpi.size-1 rank IDs
    MPI_Datatype rayt_mpi_type = MPI_DATATYPE_NULL;

    // Cached scratch buffers (populated by preallocateScratch).
    unsigned *d_keys_sorted_cache   = nullptr;
    unsigned *d_vals_sorted_cache   = nullptr;
    void     *d_temp_storage_cache  = nullptr;
    size_t    temp_storage_bytes_cache = 0;
    int      *d_begin_cache         = nullptr;

    // Custom MPI reduction: SUM for numRays, MAX for commMs — single Allreduce.
    MPI_Op        reduce_op   = MPI_OP_NULL;
    MPI_Datatype  reduce_type = MPI_DATATYPE_NULL;

    using HostContext<ray_t>::mpi;
  };

  // Payload for the combined Allreduce: SUM numRays, MAX commMs.
  // Padded to a multiple of 8 bytes so MPI can describe it as a contiguous type.
  struct ReducePayload {
    double commMs;   // MAX across ranks
    int    numRays;  // SUM across ranks
    int    _pad;     // alignment padding
  };

  inline void rafiReduceFn(void *in_, void *out_, int *count, MPI_Datatype *)
  {
    const ReducePayload *in  = static_cast<const ReducePayload *>(in_);
    ReducePayload       *out = static_cast<ReducePayload *>(out_);
    for (int i = 0; i < *count; i++) {
      out[i].numRays += in[i].numRays;
      if (in[i].commMs > out[i].commMs) out[i].commMs = in[i].commMs;
    }
  }

  template<typename ray_t>
  HostContext<ray_t> *createContext(MPI_Comm comm, int gpuID)
  {
    return new RafiImpl<ray_t>(comm, gpuID);
  }

  template<typename ray_t>
  RafiImpl<ray_t>::RafiImpl(MPI_Comm comm, int gpuID)
    : gpuID(gpuID)
  {
    mpi.comm = comm;
    MPI_Comm_rank(comm,&mpi.rank);
    MPI_Comm_size(comm,&mpi.size);

    sortBits = bitsForRange(mpi.size);

    RAFI_CUDA_CALL(Malloc((void**)&pNumOutgoing,sizeof(int)));
    RAFI_CUDA_CALL(Memset(pNumOutgoing,0,sizeof(int)));

    MPI_Type_contiguous(sizeof(ray_t), MPI_BYTE, &rayt_mpi_type);
    MPI_Type_commit(&rayt_mpi_type);

    // Register the combined SUM+MAX reduction op and its matching MPI datatype.
    MPI_Type_contiguous(sizeof(ReducePayload), MPI_BYTE, &reduce_type);
    MPI_Type_commit(&reduce_type);
    MPI_Op_create(rafiReduceFn, /*commute=*/1, &reduce_op);
  }

  template<typename ray_t>
  RafiImpl<ray_t>::~RafiImpl()
  {
    if (rayt_mpi_type != MPI_DATATYPE_NULL) MPI_Type_free(&rayt_mpi_type);
    if (reduce_type   != MPI_DATATYPE_NULL) MPI_Type_free(&reduce_type);
    if (reduce_op     != MPI_OP_NULL)       MPI_Op_free(&reduce_op);
    RAFI_CUDA_CALL_NOTHROW(Free(pNumOutgoing));
    RAFI_CUDA_CALL_NOTHROW(Free(pRaysIn));
    RAFI_CUDA_CALL_NOTHROW(Free(pRaysOut));
    RAFI_CUDA_CALL_NOTHROW(Free(pDestRank));
    RAFI_CUDA_CALL_NOTHROW(Free(pDestRayID));
    RAFI_CUDA_CALL_NOTHROW(Free(d_keys_sorted_cache));
    RAFI_CUDA_CALL_NOTHROW(Free(d_vals_sorted_cache));
    RAFI_CUDA_CALL_NOTHROW(Free(d_temp_storage_cache));
    RAFI_CUDA_CALL_NOTHROW(Free(d_begin_cache));
  }

  // Fill arr[0..n-1] = 0, 1, ..., n-1  (used to pre-initialise pDestRayID).
  __global__
  void fillIota(unsigned *arr, int n)
  {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < n) arr[tid] = (unsigned)tid;
  }

  template<typename ray_t>
  void RafiImpl<ray_t>::resizeRayQueues(size_t newSize)
  {
    SetActiveGPU forDuration(gpuID);

    RAFI_CUDA_CALL(Free(pRaysIn));
    pRaysIn = 0;
    RAFI_CUDA_CALL(Free(pRaysOut));
    pRaysOut = 0;
    RAFI_CUDA_CALL(Free(pDestRank));
    pDestRank = 0;
    RAFI_CUDA_CALL(Free(pDestRayID));
    pDestRayID = 0;

    numReserved = newSize;
    RAFI_CUDA_CALL(Malloc((void **)&pRaysIn,newSize*sizeof(*pRaysIn)));
    RAFI_CUDA_CALL(Malloc((void **)&pRaysOut,newSize*sizeof(*pRaysOut)));
    RAFI_CUDA_CALL(Malloc((void **)&pDestRank,newSize*sizeof(*pDestRank)));
    RAFI_CUDA_CALL(Malloc((void **)&pDestRayID,newSize*sizeof(*pDestRayID)));

    // pDestRayID[i] == i always: acts as the identity permutation for the
    // radix sort's value array.  Pre-init here; writeOutgoing no longer
    // writes it per-ray (saves one GPU store per emitted particle).
    { int bs = 256, nb = divRoundUp((int)newSize, bs);
      fillIota<<<nb, bs>>>(pDestRayID, (int)newSize); }
    RAFI_CUDA_SYNC_CHECK();
  }

  template<typename ray_t>
  DeviceInterface<ray_t> RafiImpl<ray_t>::getDeviceInterface()
  {
    DeviceInterface<ray_t> dd;
    dd.mpi.rank = mpi.rank;
    dd.mpi.size = mpi.size;

    dd.m_numIncoming = numIncoming;

    /*! pointer to atomic int for counting outgoing rays */
    dd.pNumOutgoing = pNumOutgoing;

    /*! max number of rays reserved for outgoing ray. asking for more
      is a error and will return null */
    dd.maxNumOutgoing = numReserved;

    dd.pDestRayID = pDestRayID;
    dd.pDestRank = pDestRank;
    dd.pRaysOut = pRaysOut;
    dd.pRaysIn = pRaysIn;

    return dd;
  }

  template<typename ray_t>
  void RafiImpl<ray_t>::preallocateScratch()
  {
    SetActiveGPU forDuration(gpuID);
    RAFI_CUDA_CALL(Free(d_keys_sorted_cache));
    RAFI_CUDA_CALL(Free(d_vals_sorted_cache));
    RAFI_CUDA_CALL(Free(d_temp_storage_cache));
    RAFI_CUDA_CALL(Free(d_begin_cache));

    RAFI_CUDA_CALL(Malloc((void**)&d_keys_sorted_cache, numReserved * sizeof(unsigned)));
    RAFI_CUDA_CALL(Malloc((void**)&d_vals_sorted_cache, numReserved * sizeof(unsigned)));
    RAFI_CUDA_CALL(Malloc((void**)&d_begin_cache,       mpi.size    * sizeof(int)));

    // Probe CUB for required temp storage size using the narrowed bit range.
    d_temp_storage_cache = nullptr;
    temp_storage_bytes_cache = 0;
    cub::DeviceRadixSort::SortPairs(d_temp_storage_cache, temp_storage_bytes_cache,
                                    pDestRank, d_keys_sorted_cache,
                                    pDestRayID, d_vals_sorted_cache,
                                    (size_t)numReserved,
                                    0, sortBits);
    RAFI_CUDA_CALL(Malloc(&d_temp_storage_cache, temp_storage_bytes_cache));
  }

  // Gather rays into destination-sorted order using the permutation produced
  // by the radix sort.  pDestRayID[tid] is the original slot index for sorted
  // position tid.
  template<typename ray_t>
  __global__
  void rearrangeRays(ray_t *pRaysOut,
                     ray_t *pRaysIn,
                     const unsigned *pDestRayID,
                     int numRays)
  {
    int tid = threadIdx.x+blockIdx.x*blockDim.x;
    if (tid >= numRays) return;
    pRaysOut[tid] = pRaysIn[pDestRayID[tid]];
  }

  // Mark the first slot for each destination rank in the sorted array.
  __global__
  void findBegin(int *d_begin, const unsigned *pDestRank, int numRays)
  {
    int tid = threadIdx.x+blockIdx.x*blockDim.x;
    if (tid >= numRays) return;

    if (tid == 0 || pDestRank[tid] != pDestRank[tid-1]) {
      d_begin[pDestRank[tid]] = tid;
    }
  }

  template<typename ray_t>
  ForwardResult RafiImpl<ray_t>::forwardRays(bool useCachedBuffers)
  {
    SetActiveGPU forDuration(gpuID);
    int numOutgoing = 0;
    RAFI_CUDA_CALL(Memcpy(&numOutgoing,pNumOutgoing,sizeof(int),cudaMemcpyDefault));

    // comm_ms starts here and covers everything through the Alltoallv and
    // Allreduces.  The sort, rearrangeRays, and findBegin kernels all run
    // asynchronously on the default stream; the blocking D2H copy of d_begin
    // (below) is the only explicit GPU sync in the hot path.
    double t_comm_start = MPI_Wtime();

    // Scratch arrays: point at cached buffers or allocate per-call.
    // Kept alive until after findBegin (d_keys_sorted) and rearrangeRays
    // (d_values_sorted) have both completed.
    unsigned *d_keys_sorted   = useCachedBuffers ? d_keys_sorted_cache  : nullptr;
    unsigned *d_values_sorted = useCachedBuffers ? d_vals_sorted_cache  : nullptr;
    void     *d_temp_storage  = useCachedBuffers ? d_temp_storage_cache : nullptr;
    size_t    temp_storage_bytes = useCachedBuffers ? temp_storage_bytes_cache : 0;

    if (numOutgoing > 0) {
      if (!useCachedBuffers) {
        RAFI_CUDA_CALL(Malloc((void **)&d_keys_sorted,   numOutgoing*sizeof(unsigned)));
        RAFI_CUDA_CALL(Malloc((void **)&d_values_sorted, numOutgoing*sizeof(unsigned)));
        // Probe for temp storage using the narrowed bit range.
        cub::DeviceRadixSort::SortPairs(d_temp_storage, temp_storage_bytes,
                                        pDestRank, d_keys_sorted,
                                        pDestRayID, d_values_sorted,
                                        (size_t)numOutgoing,
                                        0, sortBits);
        RAFI_CUDA_CALL(Malloc(&d_temp_storage, temp_storage_bytes));
      }

      // ------------------------------------------------------------------
      // Sort by destination rank (async on default stream).
      //   - Keys (pDestRank) are in [0, mpi.size-1]: only sortBits needed
      //     instead of 32, reducing the number of radix-sort passes.
      //   - Values (pDestRayID) are a pre-initialised iota; the sorted
      //     output (d_values_sorted) is the permutation for rearrangeRays.
      //   - d_keys_sorted and d_values_sorted are used directly below —
      //     no D2D copy back into pDestRank/pDestRayID (saves 8 B/particle).
      //   - No explicit sync here: CUDA default-stream ordering guarantees
      //     rearrangeRays and findBegin execute after the sort completes.
      //     The blocking D2H copy of d_begin (below) serves as the only
      //     required CPU-GPU sync before MPI_Alltoallv.
      // ------------------------------------------------------------------
      cub::DeviceRadixSort::SortPairs(d_temp_storage, temp_storage_bytes,
                                      pDestRank, d_keys_sorted,
                                      pDestRayID, d_values_sorted,
                                      (size_t)numOutgoing,
                                      0, sortBits);

      if (!useCachedBuffers)
        RAFI_CUDA_CALL(Free(d_temp_storage));

      // ------------------------------------------------------------------
      // Reorder rays into destination-sorted order (async on default stream,
      // executes after sort via stream ordering).
      // No explicit sync needed: the blocking D2H of d_begin that follows
      // findBegin (also on the same stream) waits for all preceding work,
      // ensuring pRaysOut is fully written before MPI_Alltoallv reads it.
      // ------------------------------------------------------------------
      std::swap(pRaysOut,pRaysIn);
      int bs = 1024;
      int nb = divRoundUp(numOutgoing,bs);
      if (nb)
        rearrangeRays<<<nb,bs>>>(pRaysOut, pRaysIn, d_values_sorted, numOutgoing);
    }

    // ------------------------------------------------------------------
    // Find where each rank's segment begins in the sorted array.
    // d_keys_sorted (allocated above when numOutgoing > 0) is passed
    // directly; this also frees us from keeping pDestRank sorted.
    // When numOutgoing == 0 the kernel launch is skipped (nb == 0).
    // ------------------------------------------------------------------
    int *d_begin = useCachedBuffers ? d_begin_cache : nullptr;
    if (!useCachedBuffers)
      RAFI_CUDA_CALL(Malloc((void **)&d_begin, mpi.size*sizeof(int)));
    RAFI_CUDA_CALL(Memset((void *)d_begin, -1, mpi.size*sizeof(int)));

    std::vector<int> begin(mpi.size, 0);
    {
      int bs = 1024;
      int nb = divRoundUp(numOutgoing, bs);
      if (nb)
        findBegin<<<nb,bs>>>(d_begin, d_keys_sorted, numOutgoing);
      // Blocking D2H: waits for findBegin (and all earlier stream work,
      // including rearrangeRays) to complete.  This is the only GPU sync
      // in the hot path after removing the post-sort and post-rearrange
      // cudaDeviceSynchronize() calls.
      RAFI_CUDA_CALL(Memcpy(begin.data(),d_begin,mpi.size*sizeof(int),
                            cudaMemcpyDefault));
      // No RAFI_CUDA_SYNC_CHECK here — the D2H Memcpy already synced.
    }

    // d_keys_sorted and d_values_sorted no longer needed.
    if (!useCachedBuffers) {
      RAFI_CUDA_CALL(Free(d_keys_sorted));
      RAFI_CUDA_CALL(Free(d_values_sorted));
      RAFI_CUDA_CALL(Free(d_begin));
    }

    std::vector<int> end(mpi.size);
    {
      int curEnd = numOutgoing;
      for (int i=mpi.size-1;i>=0;--i) {
        end[i] = curEnd;
        if (begin[i] != -1)
          curEnd = begin[i];
      }
    }
    {
      int curBegin = 0;
      for (int i=0;i<mpi.size;i++) {
        begin[i] = curBegin;
        curBegin = end[i];
      }
    }
    std::vector<int> sendCount(mpi.size);
    for (int i=0;i<mpi.size;i++)
      sendCount[i] = end[i] - begin[i];

    RAFI_CUDA_CALL(Memset(pNumOutgoing,0,sizeof(int)));

    // ------------------------------------------------------------------
    // Exchange per-rank send counts, then move rays with one Alltoallv.
    // Using Alltoallv replaces the N Irecv + N Isend + Waitall calls with
    // a single collective that the MPI library can optimise (e.g. via
    // SHM, NVLink, or hardware scatter-gather on the NIC).
    // ------------------------------------------------------------------
    std::vector<int> recvCount(mpi.size);
    RAFI_MPI_CALL(Alltoall(sendCount.data(), 1, MPI_INT,
                           recvCount.data(),  1, MPI_INT,
                           mpi.comm));

    std::vector<int> sdispls(mpi.size), rdispls(mpi.size);
    sdispls[0] = 0;
    rdispls[0] = 0;
    for (int i = 1; i < mpi.size; i++) {
      sdispls[i] = sdispls[i-1] + sendCount[i-1];
      rdispls[i] = rdispls[i-1] + recvCount[i-1];
    }
    numIncoming = rdispls[mpi.size-1] + recvCount[mpi.size-1];

    RAFI_MPI_CALL(Alltoallv(pRaysOut, sendCount.data(), sdispls.data(), rayt_mpi_type,
                            pRaysIn,  recvCount.data(), rdispls.data(), rayt_mpi_type,
                            mpi.comm));

    // ------------------------------------------------------------------
    // Finalize result: single Allreduce replaces the previous two
    // (SUM numRays + MAX commMs) using the custom reduce_op registered
    // at construction time.  Halves the collective overhead at small N.
    // ------------------------------------------------------------------
    ForwardResult result;
    result.numRaysInIncomingQueueThisRank = numIncoming;

    ReducePayload local_payload;
    local_payload.numRays = result.numRaysInIncomingQueueThisRank;
    local_payload.commMs  = (MPI_Wtime() - t_comm_start) * 1e3;
    local_payload._pad    = 0;

    ReducePayload global_payload{};
    RAFI_MPI_CALL(Allreduce(&local_payload, &global_payload,
                            1, reduce_type, reduce_op, mpi.comm));

    result.numRaysAliveAcrossAllRanks = global_payload.numRays;
    result.commMs                     = global_payload.commMs;

    assert(this->numIncoming == result.numRaysInIncomingQueueThisRank);
    return result;
  }

}

#define RAFI_INSTANTIATE(MyRayT)                                        \
  template rafi::HostContext<MyRayT> *                                  \
  rafi::createContext<MyRayT>(MPI_Comm comm,                            \
                              int gpuID);
