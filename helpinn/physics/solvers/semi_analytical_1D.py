import numpy as np
from helpinn.utils.dtypes import *

import matplotlib.pyplot as plt
import scienceplots
plt.style.use(['science', 'no-latex'])


class SemiAnalyticalSolver1D:
    def __init__(self, x: np.array, k2: np.array, k_zero_margin: float=1e-8):
        """_summary_

        Args:
            x (np.array): collocation points
            k2 (np.array): wavenumber squarred at collocation points
            k_zero_margin   (float):
                minimal absolute value of k before rounding to zero
        """
        self.x = x
        self.k2 = k2
        self.k_zero_margin = k_zero_margin
        self.store_intervals()
        pass    
    
    def store_intervals(self):
        '''
        Converts stored data to intervals of discretization

        input:
            pass
        output:
            pass
        stores:
            intervals   (np.array): array of [x_start, x_finish, k2] lists discretizing the region
        '''
        x = self.x
        k2 = self.k2

        k = np.sqrt(k2).astype(np_complex)
        intervals = []
        for i in range(len(x) - 1):
            intervals.append([x[i], x[i + 1], k[i]])
        dx = x[-1] - x[-2]
        intervals.append([x[-1], x[-1] + dx, k[0]])
        self.intervals = intervals
        pass


    def store_ABs(self):
        '''
        The analytical solution of Helmholtz equation
        with constant k is considerred to be
        u(x) = A*exp(ikx) + B*exp(-ikx).
        The function returns a list of A&B coefficients
        of all stored intervals.

        input:
            pass
        output:
            pass
        stores:
            ABs     (np.array): [[A0, B0], [A1, B1]...]
        '''
        intervals = self.intervals
        k_zero_margin = self.k_zero_margin

        ABs = np.array([[1, 0]], dtype=np_complex)
        for i in range(len(intervals) - 1):
            interval_n = intervals[-i - 1]
            k_n = interval_n[2]

            interval_nm1 = intervals[-i - 2]
            k_nm1 = interval_nm1[2]
            dx_nm1 = interval_nm1[1] - interval_nm1[0]

            A_n = ABs[-1][0]
            B_n = ABs[-1][1]
            e_nm1 = np.exp(1j * k_nm1 * dx_nm1)
            if np.abs(k_n) > k_zero_margin:
                if np.abs(k_nm1) > k_zero_margin:
                    dk = k_nm1 - k_n
                    sk = k_nm1 + k_n
                    A_nm1 = (A_n * sk + B_n * dk) / (2 * k_nm1 * e_nm1)
                    B_nm1 = (A_n * dk + B_n * sk) * e_nm1 / (2 * k_nm1)
                else:
                    A_nm1 = (A_n - B_n) * 1j * k_n
                    B_nm1 = A_n * (1 - 1j * k_n * dx_nm1) + B_n * (
                        1 + 1j * k_n * dx_nm1
                    )
            else:
                if np.abs(k_nm1) > k_zero_margin:
                    A_nm1 = (-A_n * 1j + B_n * k_nm1) / (2 * k_nm1 * e_nm1)
                    B_nm1 = (A_n * 1j + B_n * k_nm1) * e_nm1 / (2 * k_nm1)
                else:
                    A_nm1 = A_n
                    B_nm1 = -A_n * dx_nm1 + B_n

            ABs = np.vstack((ABs, [A_nm1, B_nm1]))
            ABs /= A_nm1
        self.ABs = ABs[::-1]
        pass


    def store_field(self, x: np.array=None):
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
        intervals = self.intervals
        ABs = self.ABs
        k_zero_margin = self.k_zero_margin

        field = np.zeros(len(x), dtype=np_complex)

        for i, (x_s, x_f, k_n) in enumerate(intervals):
            A, B = ABs[i][0], ABs[i][1]

            mask = (x <= x_f) * (x >= x_s)
            x_mask = x[mask]

            if np.abs(k_n) > k_zero_margin:
                field[mask] = A * np.exp(1j * k_n * (x_mask - x_s)) + B * np.exp(
                    -1j * k_n * (x_mask - x_s)
                )
            else:
                field[mask] = A * (x_mask - x_s) + B

        self.field = field
        pass
    

    def solve(self):
        '''
        Creates a solution from values stored
        '''
        self.store_ABs()
        self.store_field()
        pass


    def plot_k(self):
        intervals = self.intervals
        x = np.array([interval[0] for interval in intervals])
        k = np.array([interval[2] for interval in intervals])
        plt.plot(
            x,
            (k ** 2).real,
            ds="steps",
            label="Discretized $Re(k^2(x))$",
        )
        plt.plot(
            x,
            (k ** 2).imag,
            ds="steps",
            label="Discretized $Im(k^2(x))$",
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