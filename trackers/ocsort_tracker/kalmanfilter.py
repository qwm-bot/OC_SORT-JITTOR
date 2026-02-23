# -*- coding: utf-8 -*-
# kalmanfilter.py - Modified for Jittor version
# This is directly from filterpy library with minimal changes for OC_SORT
# All operations use NumPy, so it works with Jittor without modifications

import sys
import numpy as np
from numpy import dot, zeros, eye, isscalar, shape
import numpy.linalg as linalg
from copy import deepcopy
from math import log, exp, sqrt

# Simplified version - import from filterpy if available
try:
    from filterpy.stats import logpdf
    from filterpy.common import pretty_str, reshape_z
except ImportError:
    # Fallback definitions if filterpy not installed
    def logpdf(x, mean, cov):
        """Calculate the log probability density of x under Gaussian(mean, cov)."""
        x = np.asarray(x)
        mean = np.asarray(mean)
        numel = x.size
        cov = np.atleast_1d(cov)
        if cov.ndim == 1:
            cov = np.diag(cov)
        try:
            cv_chol = linalg.cholesky(cov)
        except linalg.LinAlgError:
            try:
                cv_chol = linalg.cholesky(cov + np.eye(cov.shape[0]) * 1.e-6)
            except linalg.LinAlgError:
                return np.nan

        cv_sol = linalg.solve(cv_chol, (x - mean).T).T
        log_likelihood = -0.5 * (np.sum(cv_sol ** 2, axis=-1) + numel * np.log(2 * np.pi) +
                                  2 * np.sum(np.log(np.diagonal(cv_chol))))
        return log_likelihood

    def pretty_str(label='', val='', spacing=10):
        if isinstance(val, np.ndarray):
            return f"{label} {' ' * (spacing - len(label))}: {val.shape}"
        else:
            return f"{label} {' ' * (spacing - len(label))}: {val}"

    def reshape_z(z, dim_z, ndim):
        z = np.asarray(z)
        if z.ndim == 1 and ndim == 1:
            if z.size == dim_z:
                z = z.reshape((dim_z, 1))
        return z


class KalmanFilterNew(object):
    """Kalman filter implementation for OC_SORT tracking."""

    def __init__(self, dim_x, dim_z, dim_u=0):
        if dim_x < 1:
            raise ValueError('dim_x must be 1 or greater')
        if dim_z < 1:
            raise ValueError('dim_z must be 1 or greater')
        if dim_u < 0:
            raise ValueError('dim_u must be 0 or greater')

        self.dim_x = dim_x
        self.dim_z = dim_z
        self.dim_u = dim_u

        self.x = zeros((dim_x, 1))        # state
        self.P = eye(dim_x)               # uncertainty covariance
        self.Q = eye(dim_x)               # process uncertainty
        self.B = None                     # control transition matrix
        self.F = eye(dim_x)               # state transition matrix
        self.H = zeros((dim_z, dim_x))    # measurement function
        self.R = eye(dim_z)               # measurement uncertainty
        self._alpha_sq = 1.               # fading memory control
        self.M = np.zeros((dim_x, dim_z)) # process-measurement cross correlation
        self.z = np.array([[None]*self.dim_z]).T

        self.K = np.zeros((dim_x, dim_z))
        self.y = zeros((dim_z, 1))
        self.S = np.zeros((dim_z, dim_z))
        self.SI = np.zeros((dim_z, dim_z))

        self._I = np.eye(dim_x)

        self.x_prior = self.x.copy()
        self.P_prior = self.P.copy()

        self.x_post = self.x.copy()             
        self.P_post = self.P.copy()

        self._log_likelihood = log(sys.float_info.min)
        self._likelihood = sys.float_info.min
        self._mahalanobis = None

        self.history_obs = []

        self.inv = np.linalg.inv

        self.attr_saved = None
        self.observed = False 

    def predict(self, u=None, B=None, F=None, Q=None):
        """Predict next state using Kalman filter equations."""
        if B is None:
            B = self.B
        if F is None:
            F = self.F
        if Q is None:
            Q = self.Q
        elif isscalar(Q):
            Q = eye(self.dim_x) * Q

        if B is not None and u is not None:
            self.x = dot(F, self.x) + dot(B, u)
        else:
            self.x = dot(F, self.x)

        self.P = self._alpha_sq * dot(dot(F, self.P), F.T) + Q

        self.x_prior = self.x.copy()
        self.P_prior = self.P.copy()

    def freeze(self):
        """Save parameters before non-observation forward."""
        self.attr_saved = deepcopy(self.__dict__)

    def unfreeze(self):
        if self.attr_saved is not None:
            new_history = deepcopy(self.history_obs)
            self.__dict__ = self.attr_saved
            self.history_obs = self.history_obs[:-1]
            occur = [int(d is None) for d in new_history]
            indices = np.where(np.array(occur)==0)[0]
            if len(indices) >= 2:
                index1 = indices[-2]
                index2 = indices[-1]
                box1 = new_history[index1]
                x1, y1, s1, r1 = box1 
                w1 = np.sqrt(s1 * r1)
                h1 = np.sqrt(s1 / r1)
                box2 = new_history[index2]
                x2, y2, s2, r2 = box2 
                w2 = np.sqrt(s2 * r2)
                h2 = np.sqrt(s2 / r2)
                time_gap = index2 - index1
                dx = (x2-x1)/time_gap
                dy = (y2-y1)/time_gap 
                dw = (w2-w1)/time_gap 
                dh = (h2-h1)/time_gap
                for i in range(index2 - index1):
                    x = x1 + (i+1) * dx 
                    y = y1 + (i+1) * dy 
                    w = w1 + (i+1) * dw 
                    h = h1 + (i+1) * dh
                    s = w * h 
                    r = w / float(h)
                    new_box = np.array([x, y, s, r]).reshape((4, 1))
                    self.update(new_box)
                    if not i == (index2-index1-1):
                        self.predict()

    def update(self, z, R=None, H=None):
        """Add a new measurement to the Kalman filter."""
        self._log_likelihood = None
        self._likelihood = None
        self._mahalanobis = None

        self.history_obs.append(z)
        
        if z is None:
            if self.observed:
                self.freeze()
            self.observed = False 
            self.z = np.array([[None]*self.dim_z]).T
            self.x_post = self.x.copy()
            self.P_post = self.P.copy()
            self.y = zeros((self.dim_z, 1))
            return
        
        if not self.observed:
            self.unfreeze()
        self.observed = True

        if R is None:
            R = self.R
        elif isscalar(R):
            R = eye(self.dim_z) * R

        if H is None:
            z = reshape_z(z, self.dim_z, self.x.ndim)
            H = self.H

        self.y = z - dot(H, self.x)

        PHT = dot(self.P, H.T)

        self.S = dot(H, PHT) + R
        self.SI = self.inv(self.S)
        self.K = dot(PHT, self.SI)

        self.x = self.x + dot(self.K, self.y)

        I_KH = self._I - dot(self.K, H)
        self.P = dot(dot(I_KH, self.P), I_KH.T) + dot(dot(self.K, R), self.K.T)

        self.z = deepcopy(z)
        self.x_post = self.x.copy()
        self.P_post = self.P.copy()

    def get_state(self):
        """Returns the current state estimate."""
        return self.x.copy()

    @property
    def log_likelihood(self):
        """Log-likelihood of the last measurement."""
        if self._log_likelihood is None:
            self._log_likelihood = logpdf(x=self.y, cov=self.S)
        return self._log_likelihood

    @property
    def likelihood(self):
        """Likelihood of last measurement."""
        if self._likelihood is None:
            self._likelihood = exp(self.log_likelihood)
            if self._likelihood == 0:
                self._likelihood = sys.float_info.min
        return self._likelihood

    @property
    def mahalanobis(self):
        """Mahalanobis distance of measurement."""
        if self._mahalanobis is None:
            self._mahalanobis = sqrt(float(dot(dot(self.y.T, self.SI), self.y)))
        return self._mahalanobis

    def __repr__(self):
        return f"KalmanFilterNew(dim_x={self.dim_x}, dim_z={self.dim_z})"
