#ifdef POLYSOLVE_WITH_CUSOLVER

////////////////////////////////////////////////////////////////////////////////
#include "CuSolverDN.cuh"

#include <Eigen/Dense>
#include <Eigen/Core>

#include <fstream>
#include <string>
#include <iostream>
#include <limits>
#include <stdexcept>

////////////////////////////////////////////////////////////////////////////////

namespace polysolve::linear
{

    namespace
    {
        inline void gpuErrchk(cudaError_t code)
        {
            if (code != cudaSuccess)
            {
                throw cudaGetErrorString(code);
            }
        }

        struct StreamCompletion
        {
            cudaStream_t stream;
            ~StreamCompletion() { cudaStreamSynchronize(stream); }
        };

        template <typename Value>
        void reserve_device(Value *&buffer, size_t &capacity, size_t count)
        {
            if (count <= capacity)
                return;
            if (count > std::numeric_limits<size_t>::max() / sizeof(Value))
                throw std::overflow_error("cuSolverDN device allocation size overflow");
            Value *replacement = nullptr;
            gpuErrchk(cudaMalloc(reinterpret_cast<void **>(&replacement), sizeof(Value) * count));
            if (buffer)
            {
                const cudaError_t error = cudaFree(buffer);
                if (error != cudaSuccess)
                {
                    cudaFree(replacement);
                    gpuErrchk(error);
                }
            }
            buffer = replacement;
            capacity = count;
        }

        template <typename T>
        inline cudaDataType_t cuda_type()
        {
            throw std::runtime_error("This should never be called!");
            return CUDA_R_64F;
        }

        template <>
        inline cudaDataType_t cuda_type<float>()
        {
            return CUDA_R_32F;
        }

        template <>
        inline cudaDataType_t cuda_type<double>()
        {
            return CUDA_R_64F;
        }

        template <typename T>
        inline Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> convert(const Eigen::MatrixXd &A)
        {
            return A.cast<T>();
        }

        template <>
        inline Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic> convert(const Eigen::MatrixXd &A)
        {
            return A;
        }

        template <typename T>
        inline const Eigen::Matrix<T, Eigen::Dynamic, 1> convert_vec(const Eigen::Ref<const Eigen::VectorXd> b)
        {
            return b.cast<T>();
        }

        template <>
        inline const Eigen::Matrix<double, Eigen::Dynamic, 1> convert_vec(const Eigen::Ref<const Eigen::VectorXd> b)
        {
            return b;
        }

        template <typename T>
        inline const Eigen::VectorXd convert_back(const Eigen::Matrix<T, Eigen::Dynamic, 1> &b)
        {
            const Eigen::Matrix<double, Eigen::Dynamic, 1> tmp; // = b.cast<>();
            throw std::runtime_error("This should never be called!");
            return tmp;
        }

        template <>
        inline const Eigen::VectorXd convert_back(const Eigen::Matrix<double, Eigen::Dynamic, 1> &b)
        {
            return b;
        }

        template <>
        inline const Eigen::VectorXd convert_back(const Eigen::Matrix<float, Eigen::Dynamic, 1> &b)
        {
            return b.cast<double>();
        }

    } // namespace

    template <typename T>
    CuSolverDN<T>::CuSolverDN()
    {
        init();
    }

    template <typename T>
    void CuSolverDN<T>::init()
    {
        cusolverDnCreate(&cuHandle);
        cusolverDnCreateParams(&cuParams);
        cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
        cusolverDnSetStream(cuHandle, stream);
    }

    template <typename T>
    void CuSolverDN<T>::get_info(json &params) const
    {
    }

    template <typename T>
    void CuSolverDN<T>::factorize(const StiffnessMatrix &A)
    {
        factorize_dense(Eigen::MatrixXd(A));
    }

    template <typename T>
    void CuSolverDN<T>::factorize_dense(const Eigen::MatrixXd &A)
    {
        if (A.rows() <= 0 || A.rows() != A.cols() || A.rows() > std::numeric_limits<int>::max())
            throw std::invalid_argument("[cuSolverDN] Expected a nonempty square matrix.");
        numrows = static_cast<int>(A.rows());

        reserve_device(d_A, matrix_capacity, static_cast<size_t>(A.size()));
        reserve_device(d_Ipiv, pivot_capacity, static_cast<size_t>(numrows));
        if (!d_info)
            gpuErrchk(cudaMalloc(reinterpret_cast<void **>(&d_info), sizeof(int)));
        const auto matrix = convert<T>(A);
        int info = 0;
        // Complete queued host-buffer transfers before these locals are
        // destroyed, including when a later allocation or library call fails.
        StreamCompletion completion{stream};
        gpuErrchk(cudaMemcpyAsync(d_A, matrix.data(), sizeof(T) * A.size(), cudaMemcpyHostToDevice, stream));

        cusolverDnXgetrf_bufferSize(cuHandle, cuParams, numrows, numrows, cuda_type<T>(), d_A, numrows, cuda_type<T>(), &d_lwork, &h_lwork);
        reserve_device(d_work, device_work_capacity, d_lwork);
        h_work.resize(h_lwork);
        // factorize
        cusolverStatus_t solvererr = cusolverDnXgetrf(cuHandle, cuParams, numrows, numrows, cuda_type<T>(), d_A,
                                                      numrows, d_Ipiv, cuda_type<T>(), d_work, d_lwork, h_work.data(), h_lwork, d_info);

        if (solvererr == CUSOLVER_STATUS_INVALID_VALUE)
        {
            throw std::invalid_argument("CUDA returned invalid value");
        }

        gpuErrchk(cudaMemcpyAsync(&info, d_info, sizeof(int), cudaMemcpyDeviceToHost, stream));
        gpuErrchk(cudaStreamSynchronize(stream));
    }

    template <typename T>
    void CuSolverDN<T>::solve(const Ref<const VectorXd> b, Ref<VectorXd> x)
    {
        if (!d_A || !d_info || numrows <= 0)
            throw std::logic_error("[cuSolverDN] Factorize a matrix before solve.");
        if (b.size() != numrows || x.size() != numrows)
            throw std::invalid_argument("[cuSolverDN] RHS and solution dimensions do not match the matrix.");
        // copy b to device
        reserve_device(d_b, rhs_capacity, static_cast<size_t>(b.size()));
        const auto rhs = convert_vec<T>(b);
        Eigen::Matrix<T, Eigen::Dynamic, 1> x_tmp(x.size());
        int info = 0;
        StreamCompletion completion{stream};
        gpuErrchk(cudaMemcpyAsync(d_b, rhs.data(), sizeof(T) * b.size(), cudaMemcpyHostToDevice, stream));

        // solve
        cusolverStatus_t solvererr = cusolverDnXgetrs(cuHandle, cuParams, CUBLAS_OP_N, numrows, 1,
                                                      cuda_type<T>(), d_A, numrows, d_Ipiv,
                                                      cuda_type<T>(), d_b, numrows, d_info);
        if (solvererr == CUSOLVER_STATUS_INVALID_VALUE)
        {
            throw std::invalid_argument("CUDA returned invalid value");
        }
        gpuErrchk(cudaMemcpyAsync(&info, d_info, sizeof(int), cudaMemcpyDeviceToHost, stream));

        // copy result to x
        gpuErrchk(cudaMemcpyAsync(x_tmp.data(), d_b, sizeof(T) * x.size(), cudaMemcpyDeviceToHost, stream));
        gpuErrchk(cudaStreamSynchronize(stream));
        x = convert_back<T>(x_tmp);
    }

    ////////////////////////////////////////////////////////////////////////////////

    template <typename T>
    CuSolverDN<T>::~CuSolverDN()
    {
        if (stream) cudaStreamSynchronize(stream);
        if (d_A) cudaFree(d_A);
        if (d_b) cudaFree(d_b);
        if (d_work) cudaFree(d_work);
        if (d_Ipiv) cudaFree(d_Ipiv);
        if (d_info) cudaFree(d_info);
        if (cuParams) cusolverDnDestroyParams(cuParams);
        if (cuHandle) cusolverDnDestroy(cuHandle);
        if (stream) cudaStreamDestroy(stream);

        cudaDeviceReset();
    }

} // namespace polysolve::linear

template polysolve::linear::CuSolverDN<double>::CuSolverDN();
template polysolve::linear::CuSolverDN<float>::CuSolverDN();

#endif
