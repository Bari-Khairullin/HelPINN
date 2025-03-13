import numpy as np
from scipy.special import airy
from helpinn.utils.dtypes import *

import matplotlib.pyplot as plt
import scienceplots
plt.style.use(['science', 'no-latex'])


class SemiAnalyticalSolver1D:
    def __init__(
            self, 
            x: np.array, 
            k2: np.array,
            k2_inc: float=None,
            k2_out: float=None,
            plane_waves_only: bool=True
    ):
        """_summary_

        Args:
            x (np.array): collocation points
            k2 (np.array): wavenumber squarred at collocation points
            k2_inc (float, optional): k2 of incoming plane wave
            k2_out (float, optional): k2 of outcoming plane wave
            plane_waves_only(bool, optional):
                if false, the domain is cut no only to
                constant-k pieces, but also linearly
                dependent. Uses Airy equation solutions
                near zero of k^2 and WKB solution
                in other regions.
        """
        self.x = x
        self.k2 = k2
        k = np.sqrt(k2)
        self.k = k

        if k2_inc is None:
            k2_inc = k2[0]
        if k2_out is None:
            k2_out = k2[-1]

        self.k2_inc = k2_inc
        self.k2_out = k2_out

        self.k_inc = np.sqrt(k2_inc)
        self.k_out = np.sqrt(k2_out)

        regimes = [] #0-wave, 1-linear, 2-airy, 3-wkb
        intervals = [(x[i], x[i+1], k[i]) for i in range(len(x) - 1)] #for convinient plotting
        a_ = []
        b_ = []

        if plane_waves_only:
            regimes = [0 for _ in range(len(x)-1)]
            a_ = [0 for _ in range(len(x)-1)]
            b_ = [0 for _ in range(len(x)-1)]
        else:
            for i in range(len(x) - 1):
                dx = x[i + 1] - x[i]
                dk2 = k2[i + 1] - k2[i]

                a = dk2 / dx

                a_.append(a)
                b_.append(0)
                if np.abs(a) < 1e-1:
                    if np.abs(k2[i]) < 1e-8:
                        regimes.append(1)
                    else:
                        regimes.append(0)
                else:
                    b = k2[i] - a * x[i]
                    b_[-1] = b
                    arg = np.abs((a * x[i] + b) * np.pow(a+0j, -2/3))
                    if arg < 5:
                        regimes.append(2)
                    else:
                        regimes.append(3)
        self.regimes = np.array(regimes)
        self.intervals = intervals
        self.a_ = a_
        self.b_ = b_
        pass
    
    def _fill_R(self, n, r00, r01, r10, r11):
        R = np.empty((n, 2, 2), dtype=np_complex)
        R[:, 0, 0] = r00
        R[:, 0, 1] = r01
        R[:, 1, 0] = r10
        R[:, 1, 1] = r11
        return R
    
    def _invert(self, r00, r01, r10, r11, W):
        Winv = 1 / W
        r00inv = r11 * Winv
        r01inv = -r01 * Winv
        r10inv = -r10 * Winv
        r11inv = r00 * Winv
        return r00inv, r01inv, r10inv, r11inv
    
    def _R_linear(self, x0, x1, inverse=False):
        n = len(x1)
        W = -1
        r00 = x1 - x0
        r01 = 1
        r10 = 1
        r11 = 0
        if inverse:
            r00, r01, r10, r11 = self._invert(r00, r01, r10, r11, W)
        return self._fill_R(n, r00, r01, r10, r11)
    
    def _R_wave(self, x0, x1, k0, inverse=False):
        n = len(x1)
        W = -2j * k0
        dx = x1 - x0
        expp = np.exp(1j * k0 * dx)
        expm = np.exp(-1j * k0 * dx)

        r00 = expp
        r01 = expm
        r10 = 1j * k0 * expp
        r11 = -1j * k0 * expm
        if inverse:
            r00, r01, r10, r11 = self._invert(r00, r01, r10, r11, W)
        return self._fill_R(n, r00, r01, r10, r11)
    
    def _R_airy(self, a, argairy, inverse=False):
        croota = np.pow(a+0j, 1/3)
        n = len(argairy)
        W = -croota / np.pi
        r00, r10, r01, r11 = airy(argairy)
        r10 *= -croota
        r11 *= -croota
        if inverse:
            r00, r01, r10, r11 = self._invert(r00, r01, r10, r11, W)
        return self._fill_R(n, r00, r01, r10, r11)
            
    def _R_wkb(self, k0, k1, a, inverse=False):
        n = len(k1)
        W = -2j * k0
        srootk = np.sqrt(k0 / k1 + 0j)
        cubek1 = k1 ** 3
        cubek0 = k0 ** 3
        argexp = 1j * 2 * (cubek1 - cubek0) / (3 * a)
        der_common = -a / (4 * k1**2)

        r00 = srootk * np.exp(argexp + 0j)
        r01 = srootk * np.exp(-argexp + 0j)
        r10 = (der_common + 1j * k1) * r00
        r11 = (der_common - 1j * k1) * r01
        if inverse:
            r00, r01, r10, r11 = self._invert(r00, r01, r10, r11, W)
        return self._fill_R(n, r00, r01, r10, r11)
    
    def _store_ABs(self):

        regimes = self.regimes
        x = self.x
        k2 = self.k2
        k = self.k
        n = len(x)

        Rii = np.empty((n-1, 2, 2), dtype=np_complex)
        Rij_inv = np.empty((n-1, 2, 2), dtype=np_complex)

        def slice_mask(mask):
            x0 = x[:n-1][mask]
            x1 = x[1:][mask]
            k0 = k[:n-1][mask]
            k1 = k[1:][mask]

            k20 = k2[:n-1][mask]
            k21 = k2[1:][mask]
            a = (k21 - k20) / (x1 - x0)
            b = k20 - a * x0
            return x0, x1, k0, k1, a, b
        
        mask = regimes == 0
        if mask.any():
            x0, x1, k0, k1, a, b = slice_mask(mask)
            Rii[mask] = self._R_wave(x0, x0, k0, False)
            Rij_inv[mask] = self._R_wave(x0, x1, k0, True)

        mask = regimes == 1
        if mask.any():
            x0, x1, k0, k1, a, b = slice_mask(mask)
            Rii[mask] = self._R_linear(x0, x0, False)
            Rij_inv[mask] = self._R_linear(x0, x1, True)

        mask = regimes == 2
        if mask.any():
            x0, x1, k0, k1, a, b = slice_mask(mask)
            argairy0 = -(a * x0 + b) * np.pow(a+0j, -2/3)
            argairy1 = -(a * x1 + b) * np.pow(a+0j, -2/3)
            Rii[mask] = self._R_airy(a, argairy0, False)
            Rij_inv[mask] = self._R_airy(a, argairy1, True)

        mask = regimes == 3
        if mask.any():
            x0, x1, k0, k1, a, b = slice_mask(mask)
            Rii[mask] = self._R_wkb(k0, k0, a, False)
            Rij_inv[mask] = self._R_wkb(k0, k1, a, True)

        ABs = np.array([[1, 0]], dtype=np_complex)
        Rlast = self._R_wave(
            np.array([x[-1]]), 
            np.array([x[-1]]), 
            np.array([self.k_out]),
            False
        )[0]

        AB = Rlast @ ABs[-1]
        for rii, rij_inv in zip(Rii[::-1], Rij_inv[::-1]):
            AB = rij_inv @ AB

            ABs = np.vstack((ABs, AB))
            max_id = np.argmax(np.abs(AB)).item()
            ABs /= AB[max_id]
            AB = ABs[-1]

            AB = rii @ AB

        Rfirst = self._R_wave(
            np.array([x[0]]), 
            np.array([x[0]]), 
            np.array([self.k_inc]),
            True
        )[0]
        AB = Rfirst @ AB
        ABs = np.vstack((ABs, AB))

        ABs /= AB[0]
        
        self.ABs = ABs[::-1]
        pass


    def store_field(self, x: np.array=None, k: np.array=None):
        '''
        Creates a profile of a semi-analytical solution.
        Requires ABs to be generated.

        input:
            x (np.array, optional):
                if passed, the field is stored
                at this collocation points
        output:
            pass
        stores:
            field   (np.array): complex-valued array of shape=x.shape
        '''
        if x is None:
            x = self.x
            k = self.k

        ABs = self.ABs
        ABs = ABs[1:len(ABs)-1]
        regimes = self.regimes
        intervals = self.intervals
        a_ = self.a_
        b_ = self.b_

        Field = np.zeros((len(x), 2), dtype=np_complex)
        for i in range(len(ABs)):
            AB = ABs[i]
            regime = regimes[i]
            interval = intervals[i]
            a = a_[i]
            b = b_[i]
            
            x0, x1, k0 = interval
            mask = (x >= x0) * (x <= x1)
            x_mask = x[mask]
            k_mask = k[mask]
            if regime == 0:
                Field[mask] = self._R_wave(x0, x_mask, k_mask[0]) @ AB
            elif regime == 1:
                Field[mask] = self._R_linear(x0, x_mask) @ AB
            elif regime == 2:
                argairy = -(a * x_mask + b) * np.pow(a+0j, -2/3)
                Field[mask] = self._R_airy(a, argairy) @ AB
            else:
                Field[mask] = self._R_wkb(k0, k_mask, a) @ AB
        
        self.field = Field[:, 0]
        self.field_p = Field[:, 1]
        pass
    

    def solve(self):
        '''
        Creates a solution from values stored
        '''
        self._store_ABs()
        self.store_field()
        pass


    def plot_k(self):
        intervals = self.intervals
        regimes = self.regimes
        x = np.array([interval[0] for interval in intervals])
        k = np.array([interval[2] for interval in intervals])

        flag1, flag2, flag3, flag4 = True, True, True, True
        for i in range(len(x)-1):
            if regimes[i]==0:
                if flag1:
                    plt.plot(
                        x[i:i+2], 
                        (k**2).real[i:i+2], 
                        drawstyle='steps', 
                        color='black',
                        label='Regime: Wave'
                    )
                    flag1 = False
                else:
                    plt.plot(
                        x[i:i+2], 
                        (k**2).real[i:i+2], 
                        drawstyle='steps', 
                        color='black',
                    )
            elif regimes[i]==1:
                if flag2:
                    plt.plot(
                        x[i:i+2], 
                        k[i:i+2], 
                        drawstyle='steps', 
                        color='red',
                        label='Regime: Linear'
                    )
                    flag2 = False
                else:
                    plt.plot(
                        x[i:i+2], 
                        k[i:i+2], 
                        drawstyle='steps', 
                        color='red'
                    )
            elif regimes[i]==2:
                if flag3:
                    plt.plot(
                        x[i:i+2], 
                        k[i:i+2], 
                        drawstyle='default', 
                        color='green',
                        label='Regime: Airy'
                    )
                    flag3 = False
                else:
                    plt.plot(
                        x[i:i+2], 
                        k[i:i+2], 
                        drawstyle='default', 
                        color='green'
                    )
            elif regimes[i]==3:
                if flag4:
                    plt.plot(
                        x[i:i+2], 
                        k[i:i+2], 
                        drawstyle='default', 
                        color='blue',
                        label='Regime: WKB'
                    )
                    flag4 = False
                else:
                    plt.plot(
                        x[i:i+2], 
                        k[i:i+2], 
                        drawstyle='default', 
                        color='blue'
                    )
        plt.title(f"Number of intervals: {len(intervals)}")
        plt.legend()
        plt.show()
        pass

    def energy_loss(self):
        '''
        Returns the difference between incoming wave energy
        and the sum of reflected and passed waves energies.
        '''
        ABs = self.ABs
        dE = np.abs(ABs[0][0]) ** 2 - np.abs(ABs[0][1]) ** 2 - np.abs(ABs[-1][0]) ** 2
        return dE