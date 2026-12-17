import math, time
import cupy as cp
import numpy as np
import os
import h5py

# FFT & wavenumbers
def rfft3(f, Nx, Ny, Nz): return cp.fft.rfftn(f, s = (Nx, Ny, Nz), axes = (0, 1, 2))
def irfft3(F, Nx, Ny, Nz):  return cp.fft.irfftn(F, s = (Nx, Ny, Nz), axes = (0, 1, 2))
def rfft2(f, Nx, Ny): return cp.fft.rfftn(f, s = (Nx, Ny), axes = (0, 1))
def irfft2(F, Nx, Ny):  return cp.fft.irfftn(F, s = (Nx, Ny), axes = (0, 1))

# 2D: (N, N//2+1)  ->  (M, M//2+1)
def pad2_rfft(upad_array, Nx, Ny, Mx, My):
    assert upad_array.shape == (Nx, Ny//2+1)  # Checkpoint
    pad_array = cp.zeros((Mx, My//2+1), dtype=upad_array.dtype)
    n0 = Nx//2 + 1  # nonnegative k
    # nonnegative k in the beginning of array, negative k in the end
    pad_array[:n0, :Ny//2+1] = upad_array[:n0, :]
    pad_array[Mx-(Nx-n0):, :Ny//2+1] = upad_array[n0:, :]
    # last axis (rfft) is already nonnegative k only; zeros fill the extra cols
    return pad_array

def unpad2_rfft(pad_array, Nx, Ny, Mx, My):
    upad_array = cp.empty((Nx, Ny//2+1), dtype=pad_array.dtype)
    n0 = Nx//2 + 1
    upad_array[:n0, :] = pad_array[:n0, :Ny//2+1]
    upad_array[n0:, :] = pad_array[Mx-(Nx-n0):, :Ny//2+1]
    return upad_array

# 3D: (N, N, N//2+1)  ->  (M, M, M//2+1)
def pad3_rfft(upad_array, Nx, Ny, Nz, Mx, My, Mz):
    assert upad_array.shape == (Nx, Ny, Nz//2+1)  # Checkpoint
    pad_array = cp.zeros((Mx, My, Mz//2+1), dtype=upad_array.dtype)
    n0x = Nx//2 + 1
    n0y = Ny//2 + 1
    pad_array[:n0x, :n0y, :Nz//2+1] = upad_array[:n0x, :n0y, :]
    pad_array[Mx-(Nx-n0x):, :n0y, :Nz//2+1] = upad_array[n0x:, :n0y, :]
    pad_array[:n0x, My-(Ny-n0y):, :Nz//2+1] = upad_array[:n0x, n0y:, :]
    pad_array[Mx-(Nx-n0x):, My-(Ny-n0y):, :Nz//2+1] = upad_array[n0x:, n0y:, :]
    return pad_array

def unpad3_rfft(pad_array, Nx, Ny, Nz, Mx, My, Mz):
    upad_array = cp.empty((Nx, Ny, Nz//2+1), dtype=pad_array.dtype)
    n0x = Nx//2 + 1
    n0y = Ny//2 + 1
    upad_array[:n0x, :n0y, :] = pad_array[:n0x, :n0y, :Nz//2+1]
    upad_array[n0x:, :n0y, :] = pad_array[Mx-(Nx-n0x):, :n0y, :Nz//2+1]
    upad_array[:n0x, n0y:, :] = pad_array[:n0x, My-(Ny-n0y):, :Nz//2+1]
    upad_array[n0x:, n0y:, :] = pad_array[Mx-(Nx-n0x):, My-(Ny-n0y):, :Nz//2+1]
    return upad_array

# --- Spectral upsampling for restarting at higher resolution ---
# Map rFFT spectral arrays from (N_old) to (N_new) by zero-padding high-k modes.
# IMPORTANT: scale by (N_new/N_old)^d to preserve physical-space amplitudes under NumPy/CuPy FFT conventions.
def upsample_hat_rfft3(uh_old, Nx_old, Ny_old, Nz_old, Nx_new, Ny_new, Nz_new):
    if (Nx_old, Ny_old, Nz_old) == (Nx_new, Ny_new, Nz_new):
        return uh_old
    expected = (Nx_old, Ny_old, Nz_old // 2 + 1)
    if uh_old.shape != expected:
        raise ValueError(f"Expected shape {expected} but got {uh_old.shape}")
    uh_new = pad3_rfft(uh_old, Nx_old, Ny_old, Nz_old, Nx_new, Ny_new, Nz_new)
    uh_new *= (Nx_new * Ny_new * Nz_new) / (Nx_old * Ny_old * Nz_old)
    return uh_new

def upsample_hat_rfft2(uh_old, Nx_old, Ny_old, Nx_new, Ny_new):
    if (Nx_old, Ny_old) == (Nx_new, Ny_new):
        return uh_old
    expected = (Nx_old, Ny_old // 2 + 1)
    if uh_old.shape != expected:
        raise ValueError(f"Expected shape {expected} but got {uh_old.shape}")
    uh_new = pad2_rfft(uh_old, Nx_old, Ny_old, Nx_new, Ny_new)
    uh_new *= (Nx_new * Ny_new) / (Nx_old * Ny_old)
    return uh_new

# Project to divergence-free in spectral space: u <- (I - kk^T/k^2) u
def project_incompressible(uxh, uyh, KX, KY, k2, uzh=None, KZ=None):
    # Safe denominator: only k=0 is zero; everywhere else divide by k2
    # dtype = uxh.dtype
    # denom = cp.where(k2 == 0, dtype.type(1.0), k2.astype(dtype, copy=False))
    if uzh is not None:
        div_hat = (KX * uxh + KY * uyh + KZ * uzh) / k2
        uxh_p = uxh - KX * div_hat
        uyh_p = uyh - KY * div_hat
        uzh_p = uzh - KZ * div_hat

        # In case there still be larger wavenumber due to numerical error (probably not)?
        # if dealias_mask is not None:
        #     uxh_p *= dealias_mask
        #     uyh_p *= dealias_mask
        #     uzh_p *= dealias_mask

        uxh_p[0, 0, 0] = 0.0  # Null-mode
        uyh_p[0, 0, 0] = 0.0  # Null-mode
        uzh_p[0, 0, 0] = 0.0  # Null-mode

        # Nyquist planes
        uxh_p[Nx//2, :, :] = 0.0
        uyh_p[Nx//2, :, :] = 0.0
        uzh_p[Nx//2, :, :] = 0.0

        uxh_p[:, Ny//2, :] = 0.0
        uyh_p[:, Ny//2, :] = 0.0
        uzh_p[:, Ny//2, :] = 0.0

        uxh_p[:, :, Nz//2] = 0.0
        uyh_p[:, :, Nz//2] = 0.0
        uzh_p[:, :, Nz//2] = 0.0
        return uxh_p, uyh_p, uzh_p
    else:
        div_hat = (KX * uxh + KY * uyh) / k2
        uxh_p = uxh - KX * div_hat
        uyh_p = uyh - KY * div_hat

        # In case there still be larger wavenumber due to numerical error (probably not)?
        # if dealias_mask is not None:
        #     uxh_p *= dealias_mask
        #     uyh_p *= dealias_mask

        uxh_p[0, 0] = 0.0  # Null-mode
        uyh_p[0, 0] = 0.0  # Null-mode

        # Nyquist lines
        uxh_p[Nx//2, :] = 0.0
        uyh_p[Nx//2, :] = 0.0

        uxh_p[:, Ny//2] = 0.0
        uyh_p[:, Ny//2] = 0.0
        return uxh_p, uyh_p

def grad_hat(uhat, KX, KY, KZ=None):
    if KZ is not None:
        return 1j * KX * uhat, 1j * KY * uhat, 1j * KZ * uhat
    else:
        return 1j * KX * uhat, 1j * KY * uhat

# irfftn(i * K * u_pad) in purpose of saving memory
def grad_hat_pad(u_pad, K, Mx, My, Mz, u_spec, u_real, dtype, uzh = None):
    j = u_pad.dtype.type(1j)      # matches complex64/128
    cp.multiply(u_pad, j, out=u_spec)          # use cp.multiply to write back to presented array, don't create another array'
    cp.multiply(u_spec, K, out=u_spec)  # *= Kcomp (broadcasted, no temp)
    if uzh is not None:
        u_real = irfft3(u_spec, Mx, My, Mz)
    else:
        u_real = irfft2(u_spec, Mx, My)
    return u_real


def diffusion_term(uxh, uyh, k2, nu, uzh=None):
    if uzh is not None:
        return -nu * k2 * uxh, -nu * k2 * uyh, -nu * k2 * uzh
    else:
        return -nu * k2 * uxh, -nu * k2 * uyh

# Nonlinear term
def nonlinear_term(uxh_p, uyh_p, KX_pad, KY_pad, N_x, N_y, N_z, M_x, M_y, M_z, dealias, dtype, uzh_p=None, KZ_pad=None):
    if uzh_p is not None:
        if dealias:
            # Padding
            ux_pad = pad3_rfft(uxh_p, N_x, N_y, N_z, M_x, M_y, M_z)
            uy_pad = pad3_rfft(uyh_p, N_x, N_y, N_z, M_x, M_y, M_z)
            uz_pad = pad3_rfft(uzh_p, N_x, N_y, N_z, M_x, M_y, M_z)
        else:
            # No padding
            ux_pad = uxh_p.copy()
            uy_pad = uyh_p.copy()
            uz_pad = uzh_p.copy()

        ux = irfft3(ux_pad, M_x, M_y, M_z)
        uy = irfft3(uy_pad, M_x, M_y, M_z)
        uz = irfft3(uz_pad, M_x, M_y, M_z)

        # Work buffers
        #u_spec = cp.empty_like(ux_pad)             # complex padded for reusing purpose
        #u_real = cp.empty((M, M, M), ux.dtype)     # real padded for reusing purpose

        # Nx = cp.zeros_like(ux)
        # Ny = cp.zeros_like(ux)
        # Nz = cp.zeros_like(ux)

        # omegax = uz_y - uy_z contributes to Ny, Nz
        # omegax = grad_hat_pad(uz_pad, KY_pad, M, u_spec, u_real, dtype, uz_pad).copy()    # uz_y
        # omegax -= grad_hat_pad(uy_pad, KZ_pad, M, u_spec, u_real, dtype, uz_pad)          # minus uy_z
        # Create temp and temp1 so that the code do not have to carry temporaries allong calculation
        temp = 1j * uz_pad * KY_pad
        temp1 = 1j * uy_pad *KZ_pad
        temp -= temp1
        omegax = irfft3(temp, M_x, M_y, M_z)
        Ny =  omegax * uz                                  # Ny +=  wx*uz
        Nz = -omegax * uy                                  # Nz += -wx*uy
        del omegax  # Del in the step only to make sure that there is enough space for next created array. It does not free up vram

        # omegay = ux_z - uz_x contributes to Nx, Nz
        #omegay = grad_hat_pad(ux_pad, KZ_pad, M, u_spec, u_real, dtype, uz_pad).copy()    # ux_z
        #omegay -= grad_hat_pad(uz_pad, KX_pad, M, u_spec, u_real, dtype, uz_pad)          # minus uz_x
        temp = 1j * ux_pad * KZ_pad
        temp1 = 1j * uz_pad * KX_pad
        temp -= temp1
        omegay = irfft3(temp, M_x, M_y, M_z)
        Nx = -omegay * uz                                  # Nx += -wy*uz
        Nz +=  omegay * ux                                  # Nz +=  wy*ux
        del omegay

        # omegaz = uy_x - ux_y contributes to Nx, Ny
        # omegaz = grad_hat_pad(uy_pad, KX_pad, M, u_spec, u_real, dtype, uz_pad).copy()    # uy_x
        # omegaz -= grad_hat_pad(ux_pad, KY_pad, M, u_spec, u_real, dtype, uz_pad)          # minus ux_y
        temp = 1j * uy_pad * KX_pad
        temp1 = 1j * ux_pad * KY_pad
        temp -= temp1
        omegaz = irfft3(temp, M_x, M_y, M_z)
        Nx +=  omegaz * uy                                  # Nx +=  wz*uy
        Ny += -omegaz * ux                                  # Ny += -wz*ux
        del omegaz, ux, uy, uz, temp, temp1

        Nx_pad = rfft3(Nx, M_x, M_y, M_z)
        del Nx  # For memory saving
        Ny_pad = rfft3(Ny, M_x, M_y, M_z)
        del Ny  # For memory saving
        Nz_pad = rfft3(Nz, M_x, M_y, M_z)
        del Nz  # For memory saving

        scale = M_x * M_y * M_z / (N_x * N_y * N_z)  # Normalization in the inverse FFT

        if dealias:
            Nx_h = unpad3_rfft(Nx_pad, N_x, N_y, N_z, M_x, M_y, M_z) * scale
            del Nx_pad
            Ny_h = unpad3_rfft(Ny_pad, N_x, N_y, N_z, M_x, M_y, M_z) * scale
            del Ny_pad
            Nz_h = unpad3_rfft(Nz_pad, N_x, N_y, N_z, M_x, M_y, M_z) * scale
            del Nz_pad
        else:
            Nx_h = Nx_pad
            del Nx_pad
            Ny_h = Ny_pad
            del Ny_pad
            Nz_h = Nz_pad
            del Nz_pad

        return Nx_h, Ny_h, Nz_h
    else:
        # Padding
        if dealias:
            ux_pad = pad2_rfft(uxh_p, N_x, N_y, M_x, M_y)
            uy_pad = pad2_rfft(uyh_p, N_x, N_y, M_x, M_y)
        else:
            ux_pad = uxh_p.copy()
            uy_pad = uyh_p.copy()

        ux = irfft2(ux_pad, M_x, M_y)
        uy = irfft2(uy_pad, M_x, M_y)

        # Work buffers
        # u_spec = cp.empty_like(ux_pad)             # complex padded for reusing purpose
        # u_real = cp.empty((M, M), ux.dtype)     # real padded for reusing purpose

        # omegaz = uy_x - ux_y contributes to Nx, Ny
        # omegaz = grad_hat_pad(uy_pad, KX_pad, M, u_spec, u_real, dtype).copy()    # uy_x
        # omegaz -= grad_hat_pad(ux_pad, KY_pad, M, u_spec, u_real, dtype)          # minus ux_y
        temp = 1j * uy_pad * KX_pad
        temp1 = 1j * ux_pad * KY_pad
        temp -= temp1
        omegaz = irfft2(temp, M_x, M_y)
        Nx =  omegaz * uy                                  # Nx =  wz*uy
        Ny = -omegaz * ux                                  # Ny = -wz*ux
        del omegaz, ux, uy, temp, temp1

        Nx_pad = rfft2(Nx, M_x, M_y)
        del Nx
        Ny_pad = rfft2(Ny, M_x, M_y)
        del Ny

        scale = M_x * M_y / (N_x * N_y)  # Normalization in the inverse FFT

        if dealias:
            Nx_h = unpad2_rfft(Nx_pad, N_x, N_y, M_x, M_y) * scale
            del Nx_pad
            Ny_h = unpad2_rfft(Ny_pad, N_x, N_y, M_x, M_y) * scale
            del Ny_pad
        else:
            Nx_h = Nx_pad
            del Nx_pad
            Ny_h = Ny_pad
            del Ny_pad

        return Nx_h, Ny_h

# Correction for N//2+1 in z direction
def fft_weights(Ny, Nz, dtype, dim_2):
    if not dim_2:
        nz = Nz // 2 + 1
        w = cp.ones((1, 1, nz), dtype = dtype)

        if Nz % 2 == 0:
            w[..., 1:-1] = 2.0
        else:
            w[..., 1:] = 2.0
    else:
        ny = Ny // 2 + 1
        w = cp.ones((1, ny), dtype = dtype)

        if Ny % 2 == 0:
            w[..., 1:-1] = 2.0
        else:
            w[..., 1:] = 2.0
    return w

#dissipation energy calculation directly in Fourier space to reduce error
def diss_fft(uxh, uyh, fxh, fyh, wz, dtype, uzh = None, fzh = None):
    if uzh is not None:
        N_x = uxh.shape[0]
        N_y = uxh.shape[1]
        N_z = 2 * (uxh.shape[2] - 1)
        Npts = N_x * N_y * N_z
    else:
        N_x = uxh.shape[0]
        N_y = 2 * (uxh.shape[1] - 1)
        Npts = N_x * N_y

    inner = 0
    inner += cp.conj(uxh) * fxh
    inner += cp.conj(uyh) * fyh

    if uzh is not None:
        inner += cp.conj(uzh) * fzh
        P = 1 / Npts**2 * cp.sum(wz * cp.real(inner), axis = (-3, -2, -1))
    else:
        P = 1 / Npts**2 * cp.sum(wz * cp.real(inner), axis = (-2, -1))
    return P

# CNAB2 (1 time step)
def cnab2_step(uxh, uyh, N_prev, Fx_h, Fy_h, t, dt, KX, KY, KX_pad, KY_pad, k2, N_x, N_y, N_z, M_x, M_y, M_z, dealias, dtype, denom, coef, uzh=None, Fz_h=None, KZ=None, KZ_pad=None):

    if uzh is not None:
        # Nonlinear at current state
        Nx_h, Ny_h, Nz_h = nonlinear_term(uxh, uyh, KX_pad, KY_pad, N_x, N_y, N_z, M_x, M_y, M_z, dealias, dtype, uzh, KZ_pad)
        Nx_h, Ny_h, Nz_h = project_incompressible(Nx_h, Ny_h, KX, KY, k2, Nz_h, KZ)
        
        Nx_h += Fx_h
        Ny_h += Fy_h
        Nz_h += Fz_h

        # AB2
        if N_prev is None:
            ABx = Nx_h
            ABy = Ny_h
            ABz = Nz_h
        else:
            ABx = 1.5 * Nx_h
            ABx -= 0.5 * N_prev[0]
            ABy = 1.5 * Ny_h
            ABy -= 0.5 * N_prev[1]
            ABz = 1.5 * Nz_h
            ABz -= 0.5 * N_prev[2]
            del N_prev

        # RHS (per mode)
        Rx = coef * uxh
        Rx += dt * ABx
        del ABx
        Ry = coef * uyh
        Ry += dt * ABy
        del ABy
        Rz = coef * uzh
        Rz += dt * ABz
        del ABz

        # New u
        uxh1 = Rx / denom
        uyh1 = Ry / denom
        uzh1 = Rz / denom
        del Rx, Ry, Rz

        uxh1, uyh1, uzh1 = project_incompressible(uxh1, uyh1, KX, KY, k2, uzh1, KZ)

        return uxh1, uyh1, uzh1, (Nx_h, Ny_h, Nz_h)
    else:
        # Nonlinear at current state
        Nx_h, Ny_h = nonlinear_term(uxh, uyh, KX_pad, KY_pad, N_x, N_y, N_z, M_x, M_y, M_z, dealias, dtype)
        Nx_h, Ny_h = project_incompressible(Nx_h, Ny_h, KX, KY, k2)
        
        Nx_h += Fx_h
        Ny_h += Fy_h

        # AB2
        if N_prev is None:
            ABx = Nx_h
            ABy = Ny_h
        else:
            ABx = 1.5 * Nx_h
            ABx -= 0.5 * N_prev[0]
            ABy = 1.5 * Ny_h
            ABy -= 0.5 * N_prev[1]
            del N_prev

        # RHS (per mode)
        Rx = coef * uxh
        Rx += dt * ABx
        del ABx
        Ry = coef * uyh
        Ry += dt * ABy
        del ABy

        # New u
        uxh1 = Rx / denom
        uyh1 = Ry / denom
        del Rx, Ry

        uxh1, uyh1 = project_incompressible(uxh1, uyh1, KX, KY, k2)

        return uxh1, uyh1, (Nx_h, Ny_h)

def fft_project(x_comp, y_comp, KX, KY, k2_safe, N_x, N_y, N_z, z_comp=None, KZ=None):
    if z_comp is not None:
        x_hat = rfft3(x_comp, N_x, N_y, N_z)
        y_hat = rfft3(y_comp, N_x, N_y, N_z)
        z_hat = rfft3(z_comp, N_x, N_y, N_z)
        xh_p, yh_p, zh_p = project_incompressible(x_hat, y_hat, KX, KY, k2_safe, z_hat, KZ)
        del x_hat, y_hat, z_hat
        return xh_p, yh_p, zh_p
    else:
        x_hat = rfft2(x_comp, N_x, N_y)
        y_hat = rfft2(y_comp, N_x, N_y)
        xh_p, yh_p = project_incompressible(x_hat, y_hat, KX, KY, k2_safe)
        del x_hat, y_hat
        return xh_p, yh_p

def kinetic_energy_prime(ux_hat, uy_hat, N_x, N_y, N_z, psi, Gr, uz_hat=None):
    if uz_hat is not None:
        ux = irfft3(ux_hat, N_x, N_y, N_z)
        uy = irfft3(uy_hat, N_x, N_y, N_z)
        uz = irfft3(uz_hat, N_x, N_y, N_z)
        ke = 0.5 * cp.mean(ux**2 + uy**2 + uz**2)

        # perturbation calculation
        temp = Gr / (2 * cp.pi) * cp.sin(psi)
        uy -= temp
        ke_prime = 0.5 * cp.mean(ux**2 + uy**2 + uz**2)
        ux *= uy
        temp = cp.sin(psi)
        temp *= ux          # u'_x * u'_y * sin(psi)
        stress_sin = - cp.mean(temp)
        temp = cp.cos(psi)
        temp *= ux          # u'_x * u'_y * cos(psi)
        stress_cos = - cp.mean(temp)
    else:
        ux = irfft2(ux_hat, N_x, N_y)
        uy = irfft2(uy_hat, N_x, N_y)
        ke = 0.5 * cp.mean(ux**2 + uy**2)

        # perturbation calculation
        temp = Gr / (2 * cp.pi) * cp.sin(psi)
        uy -= temp
        ke_prime = 0.5 * cp.mean(ux**2 + uy**2)
        ux *= uy
        temp = cp.sin(psi)
        temp *= ux          # u'_x * u'_y * sin(psi)
        stress_sin = - cp.mean(temp)
        temp = cp.cos(psi)
        temp *= ux          # u'_x * u'_y * cos(psi)
        stress_cos = - cp.mean(temp)

    P_prime = Gr * stress_cos
    delta = cp.arctan2(stress_sin, stress_cos)

    return ke, ke_prime, P_prime, delta

def kinetic_energy(ux_hat, uy_hat, N_x, N_y, N_z, uz_hat=None):
    if uz_hat is not None:
        ux = irfft3(ux_hat, N_x, N_y, N_z)
        uy = irfft3(uy_hat, N_x, N_y, N_z)
        uz = irfft3(uz_hat, N_x, N_y, N_z)
        ke = 0.5 * cp.mean(ux**2 + uy**2 + uz**2).item()
    else:
        ux = irfft2(ux_hat, N_x, N_y)
        uy = irfft2(uy_hat, N_x, N_y)
        ke = 0.5 * cp.mean(ux**2 + uy**2).item()
    return ke

def spectral_dissipation_rfft_prime(uxh, uyh, L, nu, wz, k2, Gr, v0, t, uzh=None):
    # Grid size from spectral array
    N_x = uxh.shape[0]
    if uzh is not None:
        N_y = uxh.shape[1]
        N_z = 2 * (uxh.shape[2] - 1)
        Npts = N_x * N_y * N_z
    else:
        N_y = 2 * (uxh.shape[1] - 1)
        Npts = N_x * N_y

    # |u_hat|^2
    u2hat = cp.abs(uxh)**2
    u2hat += cp.abs(uyh)**2
    if uzh is not None:
        u2hat += cp.abs(uzh)**2

    # Subtract the analytical base flow from its two Fourier modes, kx = +/- 1
    base_phase = 2 * cp.pi * v0 * t
    uyh_base = -0.5j * Npts * Gr / (2 * cp.pi) * cp.exp(1j * base_phase)
    if uzh is not None:
        uyh_prime_pos = uyh[1, 0, 0] - uyh_base
        uyh_prime_neg = uyh[-1, 0, 0] - cp.conj(uyh_base)
        u2hat[1, 0, 0] = cp.abs(uxh[1, 0, 0])**2
        u2hat[1, 0, 0] += cp.abs(uyh_prime_pos)**2
        u2hat[1, 0, 0] += cp.abs(uzh[1, 0, 0])**2
        u2hat[-1, 0, 0] = cp.abs(uxh[-1, 0, 0])**2
        u2hat[-1, 0, 0] += cp.abs(uyh_prime_neg)**2
        u2hat[-1, 0, 0] += cp.abs(uzh[-1, 0, 0])**2
        eps_prime = (nu / (Npts**2)) * cp.sum(u2hat * k2 * wz, axis=(0, 1, 2))
        correction = cp.abs(uyh[1, 0, 0])**2
        correction -= cp.abs(uyh_prime_pos)**2
        correction += cp.abs(uyh[-1, 0, 0])**2
        correction -= cp.abs(uyh_prime_neg)**2
        eps = eps_prime + (nu / (Npts**2)) * k2[1, 0, 0] * correction
    else:
        uyh_prime_pos = uyh[1, 0] - uyh_base
        uyh_prime_neg = uyh[-1, 0] - cp.conj(uyh_base)
        u2hat[1, 0] = cp.abs(uxh[1, 0])**2
        u2hat[1, 0] += cp.abs(uyh_prime_pos)**2
        u2hat[-1, 0] = cp.abs(uxh[-1, 0])**2
        u2hat[-1, 0] += cp.abs(uyh_prime_neg)**2
        eps_prime = (nu / (Npts**2)) * cp.sum(u2hat * k2 * wz, axis=(0, 1))
        correction = cp.abs(uyh[1, 0])**2
        correction -= cp.abs(uyh_prime_pos)**2
        correction += cp.abs(uyh[-1, 0])**2
        correction -= cp.abs(uyh_prime_neg)**2
        eps = eps_prime + (nu / (Npts**2)) * k2[1, 0] * correction

    return eps, eps_prime

def spectral_dissipation_rfft(uxh, uyh, L, nu, wz, k2, uzh=None):
    # Grid size from spectral array
    N_x = uxh.shape[0]
    if uzh is not None:
        N_y = uxh.shape[1]
        N_z = 2 * (uxh.shape[2] - 1)
        Npts = N_x * N_y * N_z
    else:
        N_y = 2 * (uxh.shape[1] - 1)
        Npts = N_x * N_y
    #dx = 2.0 * L / N

    # |\hat{u}|^2
    u2hat = cp.abs(uxh)**2
    u2hat += cp.abs(uyh)**2
    if uzh is not None:
        u2hat += cp.abs(uzh)**2

    # eps = nu / Npts^2 * sum_k w(kz) * k^2 * |\hat{u}|^2
    if uzh is not None:
        eps = (nu / (Npts**2)) * cp.sum(u2hat * k2 * wz, axis=(0, 1, 2))
    else:
        eps = (nu / (Npts**2)) * cp.sum(u2hat * k2 * wz, axis=(0, 1))

    return eps

# For the spectrum calculation
def spectral_rfft(uxh, uyh, wz, uzh=None):
    # Grid size from spectral array
    N_x = uxh.shape[0]
    if uzh is not None:
        N_y = uxh.shape[1]
        N_z = 2 * (uxh.shape[2] - 1)
        Npts = N_x * N_y * N_z
    else:
        N_y = 2 * (uxh.shape[1] - 1)
        Npts = N_x * N_y

    # |\hat{u}|^2
    u2hat = cp.abs(uxh)**2
    u2hat += cp.abs(uyh)**2
    if uzh is not None:
        u2hat += cp.abs(uzh)**2

    # e_shell = nu / Npts^2 * w(kz) * |\hat{u}|^2
    if uzh is not None:
        e_shell = (0.5 / (Npts**2)) * u2hat * wz
    else:
        e_shell = (0.5 / (Npts**2)) * u2hat * wz

    return e_shell

def h5_init(outpath, Nx, Ny, dtype=np.float64, attrs=None, Nz=None):
    os.makedirs(os.path.dirname(outpath) or ".", exist_ok=True)
    with h5py.File(outpath, "w") as f:
        # Datasets (chunked + compressed for speed/size)
        if Nz is not None:
            chunks = (1, Nx, Ny, Nz)
            for name in ("ux", "uy", "uz"):
                f.create_dataset(name, shape=(0, Nx, Ny, Nz), maxshape=(None, Nx, Ny, Nz), dtype=dtype, chunks=chunks, compression="lzf")
            for name in ("mux", "muy", "muz"):
                f.create_dataset(name, shape=(0,), maxshape=(None,), dtype=np.float64, chunks=(1024,), compression="lzf")
            f.create_dataset("t", shape=(0,), maxshape=(None,), dtype=np.float64,
                             chunks=(1024,), compression="lzf")
            f.create_dataset("ke", shape=(0,), maxshape=(None,), dtype=np.float64,
                             chunks=(1024,), compression="lzf")
            f.create_dataset("ke_mean", shape=(0,), maxshape=(None,), dtype=np.float64,
                             chunks=(1024,), compression="lzf")
            f.create_dataset("input_energy", shape=(0,), maxshape=(None,), dtype=np.float64, chunks=(1024,), compression="lzf")
            f.create_dataset("input_energy_t", shape=(0,), maxshape=(None,), dtype=np.float64, chunks=(1024,), compression="lzf")
            f.create_dataset("epsilon_t", shape=(0,), maxshape=(None,), dtype=np.float64, chunks=(1024,), compression="lzf")
            f.create_dataset("epsilon", shape=(0,), maxshape=(None,), dtype=np.float64, chunks=(1024,), compression="lzf")
            nzc = Nz//2 + 1
            hat_dtype = np.complex64 if dtype == np.float32 else np.complex128
            chunks_hat = (1, Nx, Ny, nzc)
            for name in ("ux_hat", "uy_hat", "uz_hat"):
                f.create_dataset(name, shape=(0, Nx, Ny, nzc), maxshape=(None, Nx, Ny, nzc),
                chunks=chunks_hat, compression="lzf", dtype=hat_dtype)
            f.create_dataset("energy_shell", shape=(0, Nx, Ny, nzc), maxshape=(None, Nx, Ny, nzc),
            chunks=chunks_hat, compression="lzf", dtype=np.float64)
            # Useful metadata
            f.attrs["Nx"] = Nx; f.attrs["Ny"] = Ny; f.attrs["Nz"] = Nz
        else:
            chunks = (1, Nx, Ny)
            for name in ("ux", "uy"):
                f.create_dataset(name, shape=(0, Nx, Ny), maxshape=(None, Nx, Ny), dtype=dtype, chunks=chunks, compression="lzf")
            for name in ("mux", "muy"):
                f.create_dataset(name, shape=(0,), maxshape=(None,), dtype=np.float64, chunks=(1024,), compression="lzf")
            f.create_dataset("t", shape=(0,), maxshape=(None,), dtype=np.float64,
                             chunks=(1024,), compression="lzf")
            f.create_dataset("ke", shape=(0,), maxshape=(None,), dtype=np.float64,
                             chunks=(1024,), compression="lzf")
            f.create_dataset("ke_mean", shape=(0,), maxshape=(None,), dtype=np.float64,
                             chunks=(1024,), compression="lzf")
            f.create_dataset("input_energy", shape=(0,), maxshape=(None,), dtype=np.float64, chunks=(1024,), compression="lzf")
            f.create_dataset("input_energy_t", shape=(0,), maxshape=(None,), dtype=np.float64, chunks=(1024,), compression="lzf")
            f.create_dataset("epsilon_t", shape=(0,), maxshape=(None,), dtype=np.float64, chunks=(1024,), compression="lzf")
            f.create_dataset("epsilon", shape=(0,), maxshape=(None,), dtype=np.float64, chunks=(1024,), compression="lzf")
            nzc = Ny//2 + 1
            hat_dtype = np.complex64 if dtype == np.float32 else np.complex128
            chunks_hat = (1, Nx, nzc)
            for name in ("ux_hat", "uy_hat"):
                f.create_dataset(name, shape=(0, Nx, nzc), maxshape=(None, Nx, nzc),
                chunks=chunks_hat, compression="lzf", dtype=hat_dtype)
            f.create_dataset("energy_shell", shape=(0, Nx, nzc), maxshape=(None, Nx, nzc),
            chunks=chunks_hat, compression="lzf", dtype=np.float64)
            # Useful metadata
            f.attrs["Nx"] = Nx; f.attrs["Ny"] = Ny

        # Perturbation diagnostics
        for name in ("t_prime", "ke_prime", "production_prime_t", "epsilon_prime_t", "delta_t"):
            f.create_dataset(name, shape=(0,), maxshape=(None,), dtype=np.float64,
                             chunks=(1024,), compression="lzf")
        for name in ("ke_prime_mean", "production_prime", "epsilon_prime"):
            f.create_dataset(name, shape=(0,), maxshape=(None,), dtype=np.float64,
                             chunks=(1024,), compression="lzf")

        f["delta_t"].attrs["units"] = "radian"

        if attrs:
            for k,v in attrs.items(): f.attrs[k] = v

def h5_append(outpath, uxh, uyh, ke, ke_sum, ke_count, epsilonh, eps_sum, eps_count, P_inst, P_sum, P_count, eshell_sum, eshell_count, t, N_x, N_y, N_z, size_farray, size_harray, t_stat, step, t_stat_field, uzh = None):
    # Real-space on GPU

    if uzh is not None:
        if step >= t_stat_field:
            ux = irfft3(uxh, N_x, N_y, N_z)
            uz = irfft3(uzh, N_x, N_y, N_z)
            uy = irfft3(uyh, N_x, N_y, N_z)
            e_input = P_sum / P_count
            epsilon_mean = eps_sum / eps_count
            ke_mean = ke_sum / ke_count
            eshell = eshell_sum / eshell_count
        ux_mean = cp.mean(irfft3(uxh, N_x, N_y, N_z))
        uy_mean = cp.mean(irfft3(uyh, N_x, N_y, N_z))
        uz_mean = cp.mean(irfft3(uzh, N_x, N_y, N_z))
    else:
        if step >= t_stat_field:
            ux = irfft2(uxh, N_x, N_y)
            uy = irfft2(uyh, N_x, N_y)
            e_input = P_sum / P_count
            epsilon_mean = eps_sum / eps_count
            ke_mean = ke_sum / ke_count
            eshell = eshell_sum / eshell_count
        ux_mean = cp.mean(irfft2(uxh, N_x, N_y))
        uy_mean = cp.mean(irfft2(uyh, N_x, N_y))
    # cp.cuda.runtime.deviceSynchronize()
    # Move to host
    mux_h = cp.asnumpy(ux_mean)
    muy_h = cp.asnumpy(uy_mean)
    if step >= t_stat_field:
        ux_h = cp.asnumpy(ux)
        uy_h = cp.asnumpy(uy)
        e_inputh = cp.asnumpy(e_input)
        epsilon_meanh = cp.asnumpy(epsilon_mean)
        ke_meanh = cp.asnumpy(ke_mean)
        eshellh = cp.asnumpy(eshell)
    if step >= t_stat:
        uxh_h = cp.asnumpy(uxh)
        uyh_h = cp.asnumpy(uyh)
    if uzh is not None:
        muz_h = cp.asnumpy(uz_mean)
        if step >= t_stat_field:
            uz_h = cp.asnumpy(uz)
        if step >= t_stat:
            uzh_h = cp.asnumpy(uzh)
    ke = cp.asnumpy(ke)
    epsilon_th = cp.asnumpy(epsilonh)
    e_inputth = cp.asnumpy(P_inst)

    with h5py.File(outpath, "a") as f:
        # current length
        n = f["t"].shape[0]
        # extend
        if uzh is not None:
            if step >= t_stat_field:
                for name in ["ux", "uy", "uz"]:
                    f[name].resize((size_farray+1,) + f[name].shape[1:])
                f["input_energy"].resize((1,))
                f["epsilon"].resize((1,))
                f["ke_mean"].resize((1,))
                f["energy_shell"].resize((1,) + f["energy_shell"].shape[1:])
            for name in ("mux", "muy", "muz"):
                f[name].resize((n+1,))
            if step >= t_stat:
                f["ux_hat"].resize((size_harray+1,) + f["ux_hat"].shape[1:])
                f["uy_hat"].resize((size_harray+1,) + f["uy_hat"].shape[1:])
                f["uz_hat"].resize((size_harray+1,) + f["uz_hat"].shape[1:])
        else:
            if step >= t_stat_field:
                for name in ("ux", "uy"):
                    f[name].resize((size_farray+1,) + f[name].shape[1:])
                f["input_energy"].resize((1,))
                f["epsilon"].resize((1,))
                f["ke_mean"].resize((1,))
                f["energy_shell"].resize((1,) + f["energy_shell"].shape[1:])
            for name in ("mux", "muy"):
                f[name].resize((n+1,))
            if step >= t_stat:
                f["ux_hat"].resize((size_harray+1,) + f["ux_hat"].shape[1:])
                f["uy_hat"].resize((size_harray+1,) + f["uy_hat"].shape[1:])

        f["t"].resize((n+1,))
        f["ke"].resize((n+1,))
        f["epsilon_t"].resize((n+1,))
        f["input_energy_t"].resize((n+1,))
        # write
        f["mux"][n] = mux_h
        f["muy"][n] = muy_h
        if step >= t_stat_field:
            f["ux"][size_farray, ...] = ux_h
            f["uy"][size_farray, ...] = uy_h
            f["input_energy"][0] = e_inputh
            f["epsilon"][0] = epsilon_meanh
            f["ke_mean"][0] = ke_meanh
            f["energy_shell"][0, ...] = eshellh
        if step >= t_stat:
            f["ux_hat"][size_harray, ...] = uxh_h
            f["uy_hat"][size_harray, ...] = uyh_h
        if uzh is not None:
            f["muz"][n] = muz_h
            if step >= t_stat_field:
                f["uz"][size_farray, ...] = uz_h
            if step >= t_stat:
                f["uz_hat"][size_harray, ...] = uzh_h
        f["t"][n] = float(t)
        f["ke"][n] = ke
        f["epsilon_t"][n] = epsilon_th
        f["input_energy_t"][n] = e_inputth

# Kicking the turbulence initial noise design
def divfree_noise(N_x, N_y, N_z, KX, KY, k2_safe, amp_rms, kmin=1.0, kmax=3.0, dtype=cp.float64, KZ=None):
    if KZ is not None:
        # Gaussian noise
        ux = cp.random.standard_normal((N_x, N_y, N_z), dtype=dtype)
        uy = cp.random.standard_normal((N_x, N_y, N_z), dtype=dtype)
        uz = cp.random.standard_normal((N_x, N_y, N_z), dtype=dtype)

        Ux = rfft3(ux, N_x, N_y, N_z)
        Uy = rfft3(uy, N_x, N_y, N_z)
        Uz = rfft3(uz, N_x, N_y, N_z)
        del ux, uy, uz

        # Focus on low k only instead of just quite noise
        kk = cp.sqrt(KX*KX + KY*KY + KZ*KZ)
        band = (kk >= kmin*cp.pi) & (kk <= kmax*cp.pi)
        Ux *= band
        Uy *= band
        Uz *= band

        Ux, Uy, Uz = project_incompressible(Ux, Uy, KX, KY, k2_safe, Uz, KZ)
        # Null-mode
        Ux[0, 0, 0] = 0
        Uy[0, 0, 0] = 0
        Uz[0, 0, 0] = 0

        ux = irfft3(Ux, N_x, N_y, N_z)
        uy = irfft3(Uy, N_x, N_y, N_z)
        uz = irfft3(Uz, N_x, N_y, N_z)
        del Ux, Uy, Uz

        # Target RMS amplitude
        urms = cp.sqrt(cp.mean(ux*ux + uy*uy + uz*uz))
        s = amp_rms / (urms + 1e-30)  # Add 1e-30 to avoid division by zero

        return s*ux, s*uy, s*uz
    else:
        # Gaussian noise
        ux = cp.random.standard_normal((N_x, N_y), dtype=dtype)
        uy = cp.random.standard_normal((N_x, N_y), dtype=dtype)

        Ux = rfft2(ux, N_x, N_y)
        Uy = rfft2(uy, N_x, N_y)
        del ux, uy

        # Focus on low k only instead of just quite noise
        kk = cp.sqrt(KX*KX + KY*KY)
        band = (kk >= kmin*cp.pi) & (kk <= kmax*cp.pi)
        Ux *= band
        Uy *= band

        Ux, Uy = project_incompressible(Ux, Uy, KX, KY, k2_safe)
        # Null-mode
        Ux[0, 0] = 0
        Uy[0, 0] = 0

        ux = irfft2(Ux, N_x, N_y)
        uy = irfft2(Uy, N_x, N_y)
        del Ux, Uy

        # Target RMS amplitude
        urms = cp.sqrt(cp.mean(ux*ux + uy*uy))
        s = amp_rms / (urms + 1e-30)  # Add 1e-30 to avoid division by zero

        return s*ux, s*uy

def check_finite_energy(ke, step, t):
    if not math.isfinite(ke):
        print(
            f"ERROR: non-finite KE at step {step}, "
            f"t={t:.8e}, KE={ke}",
            flush=True,
        )
        raise FloatingPointError(
            f"Simulation stopped because KE={ke} at step {step}"
        )

# Dimensional parameters
Lx_dim, Ly_dim, Lz_dim = 1.0, 2.0, 2.0 # domain size
L = Lx_dim               # characteristic length
e = 0.05                  # ellipticity
nu_dim = 1.0              # viscosity
dt_dim = 1e-8 * L**2 / nu_dim
v0_dim = 4e4 * nu_dim / (e * 2 * cp.pi * L)

# Parameters
Nx = 128                  # grid size
Ny = 128
Nz = 128
Lx = Lx_dim / L          # nondim domain size
Ly = Ly_dim / L
Lz = Lz_dim / L
Mx = (3 * Nx) // 2         # padding size
My = (3 * Ny) // 2
Mz = (3 * Nz) // 2
nu = nu_dim
v0 = v0_dim * L / nu                 # Rotational velocity
steps = 96000000          # number of time steps
save_every = 10000       # write one snapshot every N steps
print_every = 50000      # print log every N steps
t_stat = 94000000          # save point of the Fourier field for statistic purpose
t_stat_field = steps    # save point of the field for statistic
dealias = True           # 3/2 dealias
dim_2 = False            # In 2D or 3D
seed = 0
size_farray = 0          # saving size of Fourier field array
size_harray = 0          # saving size of real field
dtype = cp.float64
dt = dt_dim * nu / L**2                # time step
dt_old = dt            # old time step
samples_per_period = 1
diagnostic_every = int(1.0 / (v0 * samples_per_period * dt))   # save K'(t), P'(t), D'(t), and delta(t)
t = 0.0                  # time
Nf = cp.sqrt(1 / 2 * ((v0 / (2 * cp.pi))**2 + 1))  # normalization factor of the force
F = 2 * cp.pi * e * v0 * Nf          # Force strength
#force_amp = 100          # amplitude to strengthen the force
Gr = F / Nf    # Grashof

# Optional: CFL
# cfl = 0.3
# dx = L / N
# dt = min(dt_max, cfl * dx / (umax + 1e-12))

# Restart options
restart = True
re_id = -1

# Create save file
h5_path = "snapshots3d_gpu_ellip_Gr40000_e005_shell_Ly2_Nyq2_prime4/snapshots3d_gpu_ellip_Gr40000_e005_shell_Ly2_Nyq2_prime4.h5"

if restart:
    h5_path_new = "snapshots3d_gpu_ellip_Gr40000_e005_shell_Ly2_Nyq2_prime5/snapshots3d_gpu_ellip_Gr40000_e005_shell_Ly2_Nyq2_prime5.h5"
    # Checkpoint
    if not os.path.exists(h5_path):
        raise FileNotFoundError(
            f"restart_run=True but HDF5 file {h5_path!r} does not exist"
        )
    if not dim_2:
        h5_init(h5_path_new, Nx, Ny, attrs={
            "Lx": Lx, "Ly": Ly, "Lz": Lz,
            "nu": nu, "scheme": "CNAB2", "dealias": "3/2",
            "e": e, "Gr": float(Gr), "v0": float(v0), "dt": dt,
            "t_stat": t_stat, "diagnostic_every": diagnostic_every,
        }, Nz=Nz)
    else:
        h5_init(h5_path_new, Nx, Ny, attrs={
            "Lx": Lx, "Ly": Ly,
            "nu": nu, "scheme": "CNAB2", "dealias": "3/2",
            "e": e, "Gr": float(Gr), "v0": float(v0), "dt": dt,
            "t_stat": t_stat, "diagnostic_every": diagnostic_every,
        })
else:
    h5_path_new = h5_path
    if not dim_2:
        h5_init(h5_path, Nx, Ny, attrs={
            "Lx": Lx, "Ly": Ly, "Lz": Lz,
            "nu": nu, "scheme": "CNAB2", "dealias": "3/2",
            "e": e, "Gr": float(Gr), "v0": float(v0), "dt": dt,
            "t_stat": t_stat, "diagnostic_every": diagnostic_every,
        }, Nz=Nz)
    else:
        h5_init(h5_path, Nx, Ny, attrs={
            "Lx": Lx, "Ly": Ly,
            "nu": nu, "scheme": "CNAB2", "dealias": "3/2",
            "e": e, "Gr": float(Gr), "v0": float(v0), "dt": dt,
            "t_stat": t_stat, "diagnostic_every": diagnostic_every,
        })

# Real-space grid
x = cp.linspace(0, Lx, Nx, endpoint=False)
y = cp.linspace(0, Ly, Ny, endpoint=False)
if not dim_2:
    z = cp.linspace(0, Lz, Nz, endpoint=False)
    X, Y, Z = cp.meshgrid(x, y, z, indexing='ij')
    del x, y, z
else:
    X, Y = cp.meshgrid(x, y, indexing='ij')
    del x, y

# Spectral wavenumbers
if not dim_2:
    kx = 2.0 * cp.pi * cp.fft.fftfreq(Nx, d=Lx / Nx)
    ky = 2.0 * cp.pi * cp.fft.fftfreq(Ny, d=Ly / Ny)
    kz = 2.0 * cp.pi * cp.fft.rfftfreq(Nz, d=Lz / Nz)
    KX, KY, KZ = cp.meshgrid(kx, ky, kz, indexing='ij', sparse=True)
    del kx, ky, kz
    KX = KX.astype(dtype, copy=False)
    KY = KY.astype(dtype, copy=False)
    KZ = KZ.astype(dtype, copy=False)
    k2 = (KX**2 + KY**2 + KZ**2).astype(dtype)
    k2_safe = cp.where(k2 == 0, 1.0, k2)

    if dealias:
        kx_pad = 2.0 * cp.pi * cp.fft.fftfreq(Mx, d=Lx / Mx)
        ky_pad = 2.0 * cp.pi * cp.fft.fftfreq(My, d=Ly / My)
        kz_pad = 2.0 * cp.pi * cp.fft.rfftfreq(Mz, d=Lz / Mz)
        KX_pad, KY_pad, KZ_pad = cp.meshgrid(kx_pad, ky_pad, kz_pad, indexing='ij', sparse=True)
        del kx_pad, ky_pad, kz_pad
        KX_pad = KX_pad.astype(dtype, copy=False)
        KY_pad = KY_pad.astype(dtype, copy=False)
        KZ_pad = KZ_pad.astype(dtype, copy=False)
    else:
        KX_pad = KX.copy()
        KY_pad = KY.copy()
        KZ_pad = KZ.copy()
else:
    kx = 2.0 * cp.pi * cp.fft.fftfreq(Nx, d=Lx / Nx)
    ky = 2.0 * cp.pi * cp.fft.rfftfreq(Ny, d=Ly / Ny)
    KX, KY = cp.meshgrid(kx, ky, indexing='ij', sparse=True)
    del kx, ky
    KX = KX.astype(dtype, copy=False)
    KY = KY.astype(dtype, copy=False)
    k2 = (KX**2 + KY**2).astype(dtype)
    k2_safe = cp.where(k2 == 0, 1.0, k2)

    if dealias:
        kx_pad = 2.0 * cp.pi * cp.fft.fftfreq(Mx, d=Lx / Mx)
        ky_pad = 2.0 * cp.pi * cp.fft.rfftfreq(My, d=Ly / My)
        KX_pad, KY_pad = cp.meshgrid(kx_pad, ky_pad, indexing='ij', sparse=True)
        del kx_pad, ky_pad
        KX_pad = KX_pad.astype(dtype, copy=False)
        KY_pad = KY_pad.astype(dtype, copy=False)
    else:
        KX_pad = KX.copy()
        KY_pad = KY.copy()

# --- CN (implicit diffusion) coefficients ---
alpha = 0.5 * nu * dt
denom = 1.0 + alpha * k2
coef = 1.0 - alpha * k2
del alpha

# 3/2 padding de-alias (pad 3 / 2 more modes -> work on that -> erase the padding)
# if dealias:
#     kx_cut = (2.0/3.0) * (N//2) * (2.0*cp.pi/L)
#     ky_cut = (2.0/3.0) * (N//2) * (2.0*cp.pi/L)
#     if not dim_2:
#         kz_cut = (2.0/3.0) * (N//2) * (2.0*cp.pi/L)
#         dealias_mask = ((cp.abs(KX) <= kx_cut) &
#                         (cp.abs(KY) <= ky_cut) &
#                         (cp.abs(KZ) <= kz_cut)).astype(cp.float32)
#     else:
#         dealias_mask = ((cp.abs(KX) <= kx_cut) &
#                         (cp.abs(KY) <= ky_cut)).astype(cp.float32)
# else:
#     dealias_mask = None

# Initial condition (solenoidal)
cp.random.seed(seed)

if restart:
    # Load last snapshot and move it to GPU
    with h5py.File(h5_path, "r") as file:
        n_snap = file["t"].shape[0]
        if n_snap == 0:
            raise RuntimeError("Cannot restart: HDF5 file contains no snapshots.")

        # Negative restart_index means "from the end" (e.g. -1 = last)
        if re_id < 0:
            re_idx = n_snap + re_id
        else:
            re_idx = re_id

        if re_idx < 0 or re_idx >= n_snap:
            raise IndexError(f"restart_index={re_id} is out of range (n_snap={n_snap})")

        t = file["t"][re_idx]
        current_step = int(cp.rint(t / dt_old))

        if not dim_2:
            uxh0 = cp.asarray(file["ux_hat"][-1, ...])
            uyh0 = cp.asarray(file["uy_hat"][-1, ...])
            uzh0 = cp.asarray(file["uz_hat"][-1, ...])
            Nx0, Ny0, nzc0 = uxh0.shape
            Nz0 = 2 * (nzc0 - 1)
            if (Nx0, Ny0, Nz0) != (Nx, Ny, Nz):
                uxh_p = upsample_hat_rfft3(uxh0, Nx0, Ny0, Nz0, Nx, Ny, Nz)
                uyh_p = upsample_hat_rfft3(uyh0, Nx0, Ny0, Nz0, Nx, Ny, Nz)
                uzh_p = upsample_hat_rfft3(uzh0, Nx0, Ny0, Nz0, Nx, Ny, Nz)
            else:
                uxh_p, uyh_p, uzh_p = uxh0, uyh0, uzh0
        else:
            uxh0 = cp.asarray(file["ux_hat"][-1, ...])
            uyh0 = cp.asarray(file["uy_hat"][-1, ...])
            Nx0, nyc0 = uxh0.shape
            Ny0 = 2 * (nyc0 - 1)
            if (Nx0, Ny0) != (Nx, Ny):
                uxh_p = upsample_hat_rfft2(uxh0, Nx0, Ny0, Nx, Ny)
                uyh_p = upsample_hat_rfft2(uyh0, Nx0, Ny0, Nx, Ny)
            else:
                uxh_p, uyh_p = uxh0, uyh0

    # Clean projection on the new grid (recommended when changing resolution)
    if not dim_2:
        uxh_p, uyh_p, uzh_p = project_incompressible(uxh_p, uyh_p, KX, KY, k2_safe, uzh_p, KZ)
    else:
        uxh_p, uyh_p = project_incompressible(uxh_p, uyh_p, KX, KY, k2_safe)

    print(f"[RESTART] Loaded snapshot {re_idx} from {h5_path} at t={t:.6e}, step {current_step}")
else:
    t = 0.0
    current_step = 0
    # Taylor-Green vortex (nice, smooth)
    # ux0 =  cp.sin(X) * cp.cos(Y)
    # uy0 = -cp.cos(X) * cp.sin(Y)
    # ux0 = 0.0
    # uy0 = 0.0
    # Simple velocity
    #v_0 = 1.0
    #ux0 = (v_0 * cp.sin(2 * cp.pi * Y)).astype(dtype)
    #U0 = e * v0
    #amp_rms = 2.0 * U0
    # ux0 = cp.zeros((N, N, N), dtype = dtype)
    # uy0 = e * v0 * cp.sin(psi)

    if not dim_2:
        #uy0 = cp.zeros((N, N, N), dtype = dtype)
        #uz0 = cp.zeros((N, N, N), dtype = dtype)
        #uz0 = 0.0
        # uz0 = cp.zeros((N, N, N), dtype = dtype)
        # Add small divergence-free noise
        ux0 = 1e-2 * cp.random.standard_normal((Nx, Ny, Nz), dtype = dtype)
        uy0 = 1e-2 * cp.random.standard_normal((Nx, Ny, Nz), dtype = dtype)
        uz0 = 1e-2 * cp.random.standard_normal((Nx, Ny, Nz), dtype = dtype)
        #uxn, uyn, uzn = divfree_noise(N, KX, KY, k2_safe, amp_rms, 1.0, 3.0, dtype, KZ)
        #ux0 += uxn
        #uy0 += uyn
        #uz0 += uzn
        uxh_p, uyh_p, uzh_p = fft_project(ux0, uy0, KX, KY, k2_safe, Nx, Ny, Nz, uz0, KZ)
        del ux0, uy0, uz0
    else:
        #uy0 = cp.zeros((N, N), dtype = dtype)
        # Add small divergence-free noise
        ux0 = 1e-2 * cp.random.standard_normal((Nx, Ny), dtype = dtype)
        uy0 = 1e-2 * cp.random.standard_normal((Nx, Ny), dtype = dtype)
        #uxn, uyn = divfree_noise(N, KX, KY, k2_safe, amp_rms, 1.0, 3.0, dtype)
        #ux0 += uxn
        #uy0 += uyn
        uxh_p, uyh_p = fft_project(ux0, uy0, KX, KY, k2_safe, Nx, Ny, Nz)
        del ux0, uy0

psi = 2 * cp.pi * (X + v0 * t)

if not dim_2:
    # Robert's force
    #fx =  Gr * cp.sin(2 * cp.pi * X) * cp.cos(2 * cp.pi * Y)
    #fy = -Gr * cp.cos(2 * cp.pi * X) * cp.sin(2 * cp.pi * Y)
    #fz =  Gr * cp.sqrt(2) * cp.sin(2 * cp.pi * X) * cp.sin(2 * cp.pi * Y)
    #fx = cp.zeros((N, N, N), dtype = dtype)
    #fy = cp.zeros((N, N, N), dtype = dtype)
    #fz = cp.zeros((N, N, N), dtype = dtype)
    fx = cp.zeros((Nx, Ny, Nz), dtype = dtype)
    fy = Gr * (v0 * cp.cos(psi) + 2 * cp.pi * cp.sin(psi))
    fz = cp.zeros((Nx, Ny, Nz), dtype = dtype)
    fx_hat0, fy_hat0, fz_hat0 = fft_project(fx, fy, KX, KY, k2_safe, Nx, Ny, Nz, fz, KZ)
    del fx, fz, Y, Z
else:
    # Robert's force
    fx = cp.zeros((Nx, Ny), dtype = dtype)
    fy = Gr * (v0 * cp.cos(psi) + 2 * cp.pi * cp.sin(psi))
    #fx = cp.zeros((N, N), dtype = dtype)
    #fy = cp.zeros((N, N), dtype = dtype)
    fx_hat0, fy_hat0 = fft_project(fx, fy, KX, KY, k2_safe, Nx, Ny, Nz)
    del fx, Y

cp.get_default_memory_pool().free_all_blocks()  # Free VRAM

# Main
if not dim_2:
    print(f"[GPU] device: {cp.cuda.runtime.getDevice()}  | grid: {Nx}x{Ny}x{Nz} | dt={dt} | nu={nu} | F={F:.0f}")
else:
    print(f"[GPU] device: {cp.cuda.runtime.getDevice()}  | grid: {Nx}x{Ny} | dt={dt} | nu={nu} | F={F:.0f}")
t0 = time.time()
N_prev = None
wz = fft_weights(Ny, Nz, dtype, dim_2) # Corection for nz = N//2 +1

if not dim_2:
    uxh_p, uyh_p, uzh_p, N_prev = cnab2_step(uxh_p, uyh_p, N_prev, fx_hat0, fy_hat0, t, dt, KX, KY, KX_pad, KY_pad, k2_safe, Nx, Ny, Nz, Mx, My, Mz, dealias, dtype, denom, coef, uzh_p, fz_hat0, KZ, KZ_pad)
    #ux_hat, uy_hat, uz_hat = rk222_step(ux_hat, uy_hat, fx_hat0, fy_hat0, t, dt, KX, KY, k2, 1.0, dealias_mask, uz_hat, fz_hat0, KZ)
    #ux_hat, uy_hat, uz_hat = ark222_step(ux_hat, uy_hat, fx_hat0, fy_hat0, t, dt, KX, KY, k2, 1.0, dealias_mask, uz_hat, fz_hat0, KZ)
    ke = kinetic_energy(uxh_p, uyh_p, Nx, Ny, Nz, uzh_p)
    t += dt
    check_finite_energy(ke, current_step + 1, t)
    psi = 2 * cp.pi * (X + v0 * t)
    fy = Gr * (v0 * cp.cos(psi) + 2 * cp.pi * cp.sin(psi))
    fyh = rfft3(fy, Nx, Ny, Nz)
    del fy
    fx_hat0, fy_hat0, fz_hat0 = project_incompressible(fx_hat0, fyh, KX, KY, k2_safe, fz_hat0, KZ)
    del fyh

    # Calculate input and dissipation energy
    eshell_k = spectral_rfft(uxh_p, uyh_p, wz, uzh_p)
    P_sum = cp.array(0, dtype=cp.float64)
    P_count = 0
    eps_sum = cp.array(0, dtype=cp.float64)
    eps_count = 0
    ke_sum = cp.array(0, dtype=cp.float64)
    ke_count = 0
    eshell_sum = cp.zeros_like(eshell_k, dtype=cp.float64)
    eshell_count = 0
    ke_prime_sum = cp.array(0, dtype=cp.float64)
    P_prime_sum = cp.array(0, dtype=cp.float64)
    eps_prime_sum = cp.array(0, dtype=cp.float64)

    P_inst = diss_fft(uxh_p, uyh_p, fx_hat0, fy_hat0, wz, cp.float64, uzh_p, fz_hat0)
    epsilonh = spectral_dissipation_rfft(uxh_p, uyh_p, L, nu, wz, k2, uzh_p)

    h5_append(h5_path_new, uxh_p, uyh_p, ke, ke_sum, ke_count, epsilonh, eps_sum, eps_count, P_inst, P_sum, P_count, eshell_sum, eshell_count, t, Nx, Ny, Nz, size_farray, size_harray, t_stat, current_step + 1, t_stat_field, uzh_p)
else:
    uxh_p, uyh_p, N_prev = cnab2_step(uxh_p, uyh_p, N_prev, fx_hat0, fy_hat0, t, dt, KX, KY, KX_pad, KY_pad, k2_safe, Nx, Ny, Nz, Mx, My, Mz, dealias, dtype, denom, coef)
    #ux_hat, uy_hat = rk222_step(ux_hat, uy_hat, fx_hat0, fy_hat0, t, dt, KX, KY, k2, 1.0, dealias_mask)
    #ux_hat, uy_hat = ark222_step(ux_hat, uy_hat, fx_hat0, fy_hat0, t, dt, KX, KY, k2, 1.0, dealias_mask)
    ke = kinetic_energy(uxh_p, uyh_p, Nx, Ny, Nz)
    t += dt
    check_finite_energy(ke, current_step + 1, t)
    psi = 2 * cp.pi * (X + v0 * t)
    fy = Gr * (v0 * cp.cos(psi) + 2 * cp.pi * cp.sin(psi))
    fyh = rfft2(fy, Nx, Ny)
    del fy
    fx_hat0, fy_hat0 = project_incompressible(fx_hat0, fyh, KX, KY, k2_safe)
    del fyh

    # Calculate dissipation energy
    eshell_k = spectral_rfft(uxh_p, uyh_p, wz)
    P_sum = cp.array(0, dtype=cp.float64)
    P_count = 0
    eps_sum = cp.array(0, dtype=cp.float64)
    eps_count = 0
    ke_sum = cp.array(0, dtype=cp.float64)
    ke_count = 0
    eshell_sum = cp.zeros_like(eshell_k, dtype=cp.float64)
    eshell_count = 0
    ke_prime_sum = cp.array(0, dtype=cp.float64)
    P_prime_sum = cp.array(0, dtype=cp.float64)
    eps_prime_sum = cp.array(0, dtype=cp.float64)

    P_inst = diss_fft(uxh_p, uyh_p, fx_hat0, fy_hat0, wz, cp.float64)
    epsilonh = spectral_dissipation_rfft(uxh_p, uyh_p, L, nu, wz, k2)

    h5_append(h5_path_new, uxh_p, uyh_p, ke, ke_sum, ke_count, epsilonh, eps_sum, eps_count, P_inst, P_sum, P_count, eshell_sum, eshell_count, t, Nx, Ny, Nz, size_farray, size_harray, t_stat, current_step + 1, t_stat_field)

n_diagnostic = steps // diagnostic_every + 1
diagnostic_count = 0

t_prime = cp.empty(n_diagnostic, dtype=cp.float64)
ke_prime_t = cp.empty(n_diagnostic, dtype=cp.float64)
production_prime_t = cp.empty(n_diagnostic, dtype=cp.float64)
epsilon_prime_t = cp.empty(n_diagnostic, dtype=cp.float64)
delta_t = cp.empty(n_diagnostic, dtype=cp.float64)

for s in range(current_step + 2, steps + 1):
    if not dim_2:
        uxh_p, uyh_p, uzh_p, N_prev = cnab2_step(uxh_p, uyh_p, N_prev, fx_hat0, fy_hat0, t, dt, KX, KY, KX_pad, KY_pad, k2_safe, Nx, Ny, Nz, Mx, My, Mz, dealias, dtype, denom, coef, uzh_p, fz_hat0, KZ, KZ_pad)
        #ux_hat, uy_hat, uz_hat = rk222_step(ux_hat, uy_hat, fx_hat0, fy_hat0, t, dt, KX, KY, k2, 1.0, dealias_mask, uz_hat, fz_hat0, KZ)
        #ux_hat, uy_hat, uz_hat = ark222_step(ux_hat, uy_hat, fx_hat0, fy_hat0, t, dt, KX, KY, k2, 1.0, dealias_mask, uz_hat, fz_hat0, KZ)
        t += dt
        psi = 2 * cp.pi * (X + v0 * t)
        fy = Gr * (v0 * cp.cos(psi) + 2 * cp.pi * cp.sin(psi))
        fyh = rfft3(fy, Nx, Ny, Nz)
        del fy
        fx_hat0, fy_hat0, fz_hat0 = project_incompressible(fx_hat0, fyh, KX, KY, k2_safe, fz_hat0, KZ)
        del fyh

        # Calculate dissipation energy
        #if s >= t_stat:
        P_inst = diss_fft(uxh_p, uyh_p, fx_hat0, fy_hat0, wz, cp.float64, uzh_p, fz_hat0)

        calculate_prime = (s >= t_stat or s % diagnostic_every == 0)

        if calculate_prime:
            epsilonh, epsilon_prime = spectral_dissipation_rfft_prime(uxh_p, uyh_p, L, nu, wz, k2, Gr, v0, t, uzh_p)
            ke, ke_prime, P_prime, delta = kinetic_energy_prime(uxh_p, uyh_p, Nx, Ny, Nz, psi, Gr, uzh_p)
        else:
            epsilonh = spectral_dissipation_rfft(uxh_p, uyh_p, L, nu, wz, k2, uzh_p)

        if s >= t_stat:
            eshell_k = spectral_rfft(uxh_p, uyh_p, wz, uzh_p)
            P_sum += P_inst
            P_count += 1
            eps_sum += epsilonh
            eps_count += 1
            ke_sum += ke
            ke_count += 1
            eshell_sum += eshell_k
            eshell_count += 1
            ke_prime_sum += ke_prime
            P_prime_sum += P_prime
            eps_prime_sum += epsilon_prime

        if s % diagnostic_every == 0:
            t_prime[diagnostic_count] = t
            ke_prime_t[diagnostic_count] = ke_prime
            production_prime_t[diagnostic_count] = P_prime
            epsilon_prime_t[diagnostic_count] = epsilon_prime
            delta_t[diagnostic_count] = delta

            diagnostic_count += 1

        if s % print_every == 0:
            ke = kinetic_energy(uxh_p, uyh_p, Nx, Ny, Nz, uzh_p)
            check_finite_energy(ke, s, t)
            print(f"step {s:6d} | t={t:.4f} | KE={ke:.6e}", flush=True)

        if s % save_every == 0:
            ke = kinetic_energy(uxh_p, uyh_p, Nx, Ny, Nz, uzh_p)
            h5_append(h5_path_new, uxh_p, uyh_p, ke, ke_sum, ke_count, epsilonh, eps_sum, eps_count, P_inst, P_sum, P_count, eshell_sum, eshell_count, t, Nx, Ny, Nz, size_farray, size_harray, t_stat, s, t_stat_field, uzh_p)
            if s >= t_stat:
                size_harray += 1
            if s >= t_stat_field:
                size_farray += 1
    else:
        uxh_p, uyh_p, N_prev = cnab2_step(uxh_p, uyh_p, N_prev, fx_hat0, fy_hat0, t, dt, KX, KY, KX_pad, KY_pad, k2_safe, Nx, Ny, Nz, Mx, My, Mz, dealias, dtype, denom, coef)
        #ux_hat, uy_hat = rk222_step(ux_hat, uy_hat, fx_hat0, fy_hat0, t, dt, KX, KY, k2, 1.0, dealias_mask)
        #ux_hat, uy_hat = ark222_step(ux_hat, uy_hat, fx_hat0, fy_hat0, t, dt, KX, KY, k2, 1.0, dealias_mask)
        t += dt
        psi = 2 * cp.pi * (X + v0 * t)
        fy = Gr * (v0 * cp.cos(psi) + 2 * cp.pi * cp.sin(psi))
        fyh = rfft2(fy, Nx, Ny)
        del fy
        fx_hat0, fy_hat0 = project_incompressible(fx_hat0, fyh, KX, KY, k2_safe)
        del fyh

        # Calculate dissipation energy
        #if s >= t_stat:
        P_inst = diss_fft(uxh_p, uyh_p, fx_hat0, fy_hat0, wz, cp.float64)

        calculate_prime = (s >= t_stat or s % diagnostic_every == 0)

        if calculate_prime:
            epsilonh, epsilon_prime = spectral_dissipation_rfft_prime(uxh_p, uyh_p, L, nu, wz, k2, Gr, v0, t)
            ke, ke_prime, P_prime, delta = kinetic_energy_prime(uxh_p, uyh_p, Nx, Ny, Nz, psi, Gr)
        else:
            epsilonh = spectral_dissipation_rfft(uxh_p, uyh_p, L, nu, wz, k2)

        if s >= t_stat:
            eshell_k = spectral_rfft(uxh_p, uyh_p, wz)
            P_sum += P_inst
            P_count += 1
            eps_sum += epsilonh
            eps_count += 1
            ke_sum += ke
            ke_count += 1
            eshell_sum += eshell_k
            eshell_count += 1
            ke_prime_sum += ke_prime
            P_prime_sum += P_prime
            eps_prime_sum += epsilon_prime

        if s % diagnostic_every == 0:
            t_prime[diagnostic_count] = t
            ke_prime_t[diagnostic_count] = ke_prime
            production_prime_t[diagnostic_count] = P_prime
            epsilon_prime_t[diagnostic_count] = epsilon_prime
            delta_t[diagnostic_count] = delta

            diagnostic_count += 1

        if s % print_every == 0:
            ke = kinetic_energy(uxh_p, uyh_p, Nx, Ny, Nz)
            check_finite_energy(ke, s, t)
            print(f"step {s:6d} | t={t:.4f} | KE={ke:.6e}", flush=True)

        if s % save_every == 0:
            ke = kinetic_energy(uxh_p, uyh_p, Nx, Ny, Nz)
            h5_append(h5_path_new, uxh_p, uyh_p, ke, ke_sum, ke_count, epsilonh, eps_sum, eps_count, P_inst, P_sum, P_count, eshell_sum, eshell_count, t, Nx, Ny, Nz, size_farray, size_harray, t_stat, s, t_stat_field)
            if s >= t_stat:
                size_harray += 1
            if s >= t_stat_field:
                size_farray += 1

cp.cuda.runtime.deviceSynchronize()

# Save perturbation time series and statistically steady means.
perturbation_data = {
    "t_prime": cp.asnumpy(t_prime[:diagnostic_count]),
    "ke_prime": cp.asnumpy(ke_prime_t[:diagnostic_count]),
    "production_prime_t": cp.asnumpy(production_prime_t[:diagnostic_count]),
    "epsilon_prime_t": cp.asnumpy(epsilon_prime_t[:diagnostic_count]),
    "delta_t": cp.asnumpy(delta_t[:diagnostic_count]),
}
with h5py.File(h5_path_new, "a") as f:
    for name, values in perturbation_data.items():
        f[name].resize((values.size,))
        f[name][...] = values

    if ke_count > 0:
        perturbation_mean = {
            "ke_prime_mean": (ke_prime_sum / ke_count).item(),
            "production_prime": (P_prime_sum / P_count).item(),
            "epsilon_prime": (eps_prime_sum / eps_count).item(),
        }
        for name, value in perturbation_mean.items():
            f[name].resize((1,))
            f[name][0] = value

if ke_count == 0:
    print("WARNING: t_stat was not reached; perturbation means were not saved.", flush=True)

print(f"Done in {time.time()-t0:.2f}s")
