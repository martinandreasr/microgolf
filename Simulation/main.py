import numpy as np
#from scipy.fft import dstn, idstn
import time
import pygame
import asyncio
from fonctions import *

#Simulation adaptée de tutoriels par Mr. P Solver: https://www.youtube.com/watch?v=DF1SnjXZcbM https://www.youtube.com/watch?v=kVjg3jbM3Pw

#Initialisation de pygame
screenx = 512
screeny = 512

pygame.display.init()
screen = pygame.display.set_mode((screenx, screeny))
pygame.display.set_caption('Jumper Builder')
clock = pygame.time.Clock()

#initialisation des variables
N = 256
Lx = 1.0
Ly = 1.0
x = np.linspace(0, Lx, N)
y = np.linspace(0, Ly, N)
dx = x[1] - x[0]
dy = y[1] - y[0]
X, Y = np.meshgrid(x, y, indexing = 'xy') #la forme de XY et de V déterminent la forme de la map
V = np.zeros((N, N), dtype = np.float64)

#génération d'une onde: x0 et y0 les coordonnées du pic gaussien, sigma_x et y les largeurs gaussiennes,
#kx et ky les quantités de mouvement initiales, esayer de garder entre 0 et 160
#renommer en gaussian wave je pense
def gaussian_wave(X, Y, dx, dy, x0 = 0.35, y0 = 0.5, sigma_x = 0.07, sigma_y = 0.1, kx = 80.0, ky = 0.0):

    psi = (np.exp(-(X - x0)**2 / (4 * sigma_x**2)-(Y - y0)**2 / (4 * sigma_y**2)) *
           np.exp(1j * (kx * (X - x0) + ky * (Y - y0))))

    psi = psi[1:-1, 1:-1].astype(np.complex128) # retrait des bords de la map: retirer les murs aussi? Certaines zones entières?
    norm = np.sum(np.abs(psi) ** 2)*dx*dy #renormalisation
    psi = psi/np.sqrt(norm)
    return psi

async def evolve_density(V, psi0, dx, dy, total_time, fps=30, playback_duration = 15, substeps_per_frame = 8):
    Ny, Nx = V.shape
    nx = Nx - 2
    ny = Ny - 2
    n_frames = int(fps*playback_duration)
    frame_dt = total_time/(n_frames-1)
    dt = frame_dt/substeps_per_frame

    #vérifier:
    if psi0.shape != (ny, nx):
        print("Erreur: Psi0 a des dimensions incorrectes")
    if not np.all(np.isfinite(V)):
        print("Erreur: V contient des valeurs infinies")
    if total_time <=0 or substeps_per_frame < 1:
        print("Erreur: paramètres temporels invalides")

    V_int = V[1:-1, 1:-1] #enlever les bords du potentiel

    # Valeurs propres de l'Énergie cinétique
    px = np.arange(1, nx+1)
    py = np.arange(1, ny+1)
    Tx = 2*np.sin(np.pi*px/(2*(Nx-1)))**2/dx**2
    Ty = 2*np.sin(np.pi*py/(2*(Ny-1)))**2/dy**2
    T_eigenvalues = Ty[:,None] + Tx[None,:]

    potential_phase = np.exp(-0.5j*V_int*dt) #phases à appliquer
    kinetic_phase = np.exp(-1j*T_eigenvalues*dt)

    #initialisation du tableau de densités
    density_frames = np.zeros((n_frames, Ny, Nx), dtype = np.float32)

    psi = np.array(psi0, dtype = np.complex128, copy = True)
    norms = np.zeros(n_frames) # vérifier la norme

    norms[0] = np.sum(np.abs(psi) ** 2)*dx*dy
    density_frames[0,1:-1, 1:-1] = np.abs(psi)**2
    deltat = 0.0

    maxtheorique = np.max(density_frames[0].flatten())

    #boucle temporelle
    for frame in range(1, n_frames):
        do_gamechecks()
        bfr = time.time()
        for h in range(substeps_per_frame):

            #Demi-évolution sous le potentiel
            psi *= potential_phase

            #passage dans la base sinusoïdale
            psi_k = transform.dstn(psi)

            #évolution cinétique
            psi_k *= kinetic_phase

            #retour dans l'espace des positions
            psi = transform.idstn(psi_k)

            #seconde demi-évolution sous le potentiel
            psi *= potential_phase

        density = np.abs(psi)**2
        density_frames[frame,1:-1, 1:-1] = density
        norms[frame] = np.sum(np.abs(psi) ** 2)*dx*dy
        render_simulation(density_frames[frame], maxtheorique)
        deltat += time.time()-bfr
        clock.tick(30)
        await asyncio.sleep(0)

    frametimings = np.linspace(0, total_time, n_frames)
    print(deltat/n_frames)
    return density_frames, frametimings, norms

def do_gamechecks():
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            pygame.quit()
            exit()

def render_simulation(frame, maxx):
    screen.fill((0, 0, 0))
    global V

    couleurs_particule = [0,168,78]

    #générer les couleurs en fonction de la probabilité
    a = frame.copy()  # pour les densités endessous de maxx
    a[a>maxx] = maxx
    R = (couleurs_particule[0]*np.sqrt(a/maxx)).astype(int)
    G = (couleurs_particule[1]*np.sqrt(a/maxx)).astype(int)
    B = (couleurs_particule[2]*np.sqrt(a/maxx)).astype(int)

    extra = frame.copy() #Pour les densités qui dépassent maxx: aller jusqu'au blanc
    extra -= maxx
    extra[extra<0] = 0.0
    seuil = 2*maxx
    extra[extra>seuil] = seuil
    R += ((255-couleurs_particule[0])*(extra/seuil)).astype(int)
    G += ((255-couleurs_particule[1])*(extra/seuil)).astype(int)
    B += ((200-couleurs_particule[2])*(extra/seuil)).astype(int)

    #ajouter le potentiel
    vmax = np.max(V.flatten())
    B += (128*V/vmax).astype(int)
    R += (32*V/vmax).astype(int)
    B[B>255] = 255
    R[R>255] = 255
    G[G>255] = 255

    RGB = np.zeros((frame.shape[0], frame.shape[1], 3), dtype=np.uint8)
    RGB[:,:,0] = R
    RGB[:,:,1] = G
    RGB[:,:,2] = B

    surf = pygame.surfarray.make_surface(RGB)
    bigsurf = pygame.transform.scale(surf, (screenx, screeny))
    screen.blit(bigsurf, (0, 0))
    pygame.display.update()

def Pack4bytes(c1,c2,c3,c4) :
    result = c1 << 24 | c2 << 16 | c3 << 8 | c4
    return result

def create_V(x, y):
    return 50000*(1-x) + 15000*np.abs(y-0.5)

#test avec un mur vertical
V.fill(0)
V = create_V(X, Y)
wall_x = 0.8
wall_width = 0.02
V_wall = 29000

V[(X >= wall_x) & (X <= wall_x + wall_width)] += V_wall

psi = gaussian_wave(X, Y, dx, dy, kx = 0.0, sigma_x=0.03, sigma_y=0.03)

x0 = 0.35 #ces paramètres sont utilisés pour calculer la durée de la simulation, pas générer la fonction
kx = 80.0
v_particule = np.sin(kx*dx)/dx
total_time = 6*(wall_x-x0)/v_particule

#initialisation des transformées de Fourier,
"Modifier en cas de changement de la taille de l'environnement pendant le jeu!!!!!"
#####
psi = np.array(psi, dtype=np.complex128, copy=True)
transform = DST2Numpy(psi.shape)

async def main():
    while True:

        density_frames, times, norms = await evolve_density(V, psi, dx, dy, total_time, substeps_per_frame = 8, playback_duration = 10)

        await asyncio.sleep(0)

asyncio.run(main())