
import numpy as np

#Fonctions trouvées d'internet
class DST2Numpy:

    def __init__(self, shape):
        ny, nx = shape

        self.ny = ny
        self.nx = nx

        # Tableaux d'extension réutilisables
        self.ext_y = np.zeros(
            (nx, 2*(ny+1)), dtype=np.complex128
        )

        self.ext_x = np.zeros(
            (ny, 2*(nx+1)), dtype=np.complex128
        )

        # Tableaux de résultats intermédiaires
        self.tmp = np.empty(
            (nx, ny), dtype=np.complex128
        )

        self.out = np.empty(
            (ny, nx), dtype=np.complex128
        )

        # Facteurs de normalisation précalculés
        self.cy = 1j / np.sqrt(2*(ny+1))
        self.cx = 1j / np.sqrt(2*(nx+1))


    def _dst_last(self, a, ext, n, factor, out):

        # Remplissage de l'extension antisymétrique
        ext[..., 1:n+1] = a
        ext[..., n+2:] = -a[..., ::-1]

        # FFT
        F = np.fft.fft(ext, axis=-1)

        # Extraction de la DST-I normalisée
        np.multiply(
            F[..., 1:n+1],
            factor,
            out=out
        )

        return out


    def dstn(self, a):

        a = np.asarray(a)

        if a.shape != (self.ny, self.nx):
            raise ValueError("Dimensions incorrectes")

        if not np.iscomplexobj(a):
            raise TypeError("Cette implémentation attend un tableau complexe")

        # Transformation selon y
        self._dst_last(
            a.T, self.ext_y, self.ny, self.cy, self.tmp
        )

        # Transformation selon x
        return self._dst_last(
            self.tmp.T, self.ext_x, self.nx, self.cx, self.out
        )


    def idstn(self, a):
        # DST-I orthonormale = son propre inverse
        return self.dstn(a)
