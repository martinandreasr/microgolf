import numpy as np
#from scipy.fft import dstn, idstn
import time
import pygame
import asyncio
from fonctions import *

#Simulation adaptée de tutoriels par Mr. P Solver: https://www.youtube.com/watch?v=DF1SnjXZcbM https://www.youtube.com/watch?v=kVjg3jbM3Pw

Portraittest = False

#Initialisation de pygame
pygame.display.init()
if Portraittest:
    screen = pygame.display.set_mode((400, 800))
else:
    screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
display_width, display_height = pygame.display.get_surface().get_size()
pygame.display.set_caption('Microgolf')
clock = pygame.time.Clock()

#Paramètres internes du jeu
N = 257 #résolution de la simulation
min_topleft_ui_size = 0.2
min_bottomright_ui_size = 0.2
margin_around_sim = 0.02
sim_pos = (0,0)
min_scrolling_buttons = 3

#initialisation des variables
Lx = 1.0
Ly = 1.0
x = np.linspace(0, Lx, N)
y = np.linspace(0, Ly, N)
dx = x[1] - x[0]
dy = y[1] - y[0]
particle_mass = 8
X, Y = np.meshgrid(x, y, indexing = 'xy') #la forme de XY et de V déterminent la forme de la map
V = np.zeros((N, N), dtype = np.float64)
Simulating = False
buttons = [] #Liste des boutons à l'écran
potentiels = [] #Liste des objets de potentiel sur la carte

Vtypes = ["wall", "slope", "canal", "coswall"]
Vdefaults = {"wall":[(0.5, 0.5), {"orientation":0, "width":0.02, "height":0.5, "value":10378}],
#Attention: les murs de potentiels identiques modulo 2pi/deltaT ont un effet identique sur la particule.
#Explorer un mur progressif avec 1-cos(pi u)/2 de chaque côté
             "slope":[(0.5, 0.5), {"orientation":0, "width":1, "height":1, "start value":50000, "end value":0}],
             "canal":[(0.5, 0.5), {"orientation":0, "width":1, "height":1, "exterior value":5000, "interior value":0}],
             "coswall":[(0.5, 0.5), {"orientation":0, "width":0.03, "height":0.5, "value":10378}]}

#Calcul de l'interface
if display_width > display_height:
    orientation = "Landscape"
    simsize = (1-(2*margin_around_sim))*display_height
    sim_pos = (int((display_width-simsize)/2), int((display_height-simsize)/2))

    if simsize > (1-(min_topleft_ui_size+min_bottomright_ui_size+(2*margin_around_sim)))*display_width:
        simsize = (1-(min_topleft_ui_size+min_bottomright_ui_size+(2*margin_around_sim)))*display_width
        sim_pos = (int((min_topleft_ui_size + margin_around_sim)*display_width), int((display_height-simsize) / 2))

    topleft_squaresize = sim_pos[0] - margin_around_sim*display_width*2 #taille maximale d'un carré dans un élément d'interface
    bottomright_squaresize = display_width - (sim_pos[0] + simsize) - margin_around_sim*display_width*2
    marginsize = margin_around_sim*display_width
else:
    orientation = "Portrait"
    simsize = (1-(2*margin_around_sim))*display_width
    sim_pos = (int((display_width-simsize)/2), int((display_height-simsize)/2))

    if simsize > (1-(min_topleft_ui_size+min_bottomright_ui_size+(2*margin_around_sim)))*display_height:
        simsize = (1-(min_topleft_ui_size+min_bottomright_ui_size+(2*margin_around_sim)))*display_height
        sim_pos = (int((display_width-simsize)/2), int((min_topleft_ui_size + margin_around_sim)*display_height))

    topleft_squaresize = sim_pos[1] - margin_around_sim * display_height*2  # taille maximale d'un carré dans un élément d'interface
    bottomright_squaresize = display_height - (sim_pos[1] + simsize) - margin_around_sim * display_height*2
    marginsize = margin_around_sim * display_height

class button: #All types of buttons for the game
    global orientation, simsize, display_height, display_width, screen, margin_around_sim, topleft_squaresize, bottomright_squaresize

    def __init__(self, type, startpos, dim, action = "remove", order = 0):
        self.type = type
        self.startpos = startpos
        self.dim = dim
        self.order = order
        self.action = action

    def render(self):
        texture = pygame.Surface(self.dim)
        texture.fill(self.type)
        screen.blit(texture, self.startpos)

    def clickcheck(self, pos): #attention: modifier quand on rajoute le scrolling
        if (pos[0] >= self.startpos[0]) and (pos[0] <= self.startpos[0] + self.dim[0]) and (pos[1] >= self.startpos[1]) and (pos[1] <= self.startpos[1] + self.dim[1]):
            return True
        else:
            return False

""" CLASSE DES POTENTIELS A PLACER ET DATA PAR TYPE 
wall/coswall:
 - orientation
 - width
 - height
 - value

slope:
 - orientation
 - width
 - height
 - start value
 - end value
 
canal:
 - orientation
 - width
 - height
 - exterior value
 - interior value
""" #Ajouter: tunnel (deux barrières),  lentille

class Potentiel:
    global N, wall_x, wall_width, V_wall, X, Y
    def __init__(self,type, centerpos, data):
        self.type = type
        self.data = data
        self.center = centerpos
        self.calculate_contribution()

    def update_jangle(self):
        self.jangle = np.cos(np.radians(self.data["orientation"])) + 1j * np.sin(np.radians(self.data["orientation"]))

    def calculate_contribution(self):
        self.update_jangle()
        self.contribution = np.zeros((N, N), dtype = np.float64)
        if self.type == "wall":
            self.contribution = self.wallfunc(X,Y)
        if self.type == "slope":
            self.contribution = self.slopefunc(X,Y)
        if self.type == "canal":
            self.contribution = self.canalfunc(X,Y)
        if self.type == "coswall":
            X0, Y0 = rotate(X, Y, self.center[0], self.center[1], np.conj(self.jangle))
            self.contribution += self.triglissage(N, X0, Y0, self.center[0] - self.data['width'] / 2, self.center[0],
                                                  self.center[1] - self.data["height"] / 2,
                                                  self.center[1] + self.data["height"] / 2, 0, self.data['value'])
            self.contribution += self.triglissage(N, X0, Y0, self.center[0], self.center[0] + self.data['width']/2,
                                                  self.center[1] - self.data["height"] / 2,
                                                  self.center[1] + self.data["height"] / 2, self.data["value"], 0)

        self.contribution[self.contribution<0] = 0

    def wallfunc(self,X0,Y0):
        val = np.zeros((N, N), dtype = np.float64)
        X0, Y0 = rotate(X0, Y0, self.center[0], self.center[1], np.conj(self.jangle))
        x_condition = (X0 >= self.center[0] - self.data["width"]/2) & (X0 <= self.center[0]+self.data["width"]/2)
        y_condition = (Y0 >= self.center[1] - self.data["height"]/2) & (Y0 <= self.center[1]+self.data["height"]/2)
        val[x_condition & y_condition] = self.data["value"]
        return val

    def slopefunc(self,X0,Y0):
        val = np.zeros((N, N), dtype=np.float64)
        X0, Y0 = rotate(X0, Y0, self.center[0], self.center[1], np.conj(self.jangle))
        x_condition = (X0 < self.center[0] - self.data["width"]/2) | (X0 > self.center[0]+self.data["width"]/2)
        y_condition = (Y0 < self.center[1] - self.data["height"]/2) | (Y0 > self.center[1]+self.data["height"]/2)
        val = self.data['end value']*((X0-(self.center[0] - self.data["width"]/2))/self.data['width']) + self.data['start value']*((-X0+(self.center[0] + self.data["width"]/2))/self.data['width'])
        val[x_condition | y_condition] = 0
        return val

    def canalfunc(self,X0,Y0):
        val = np.zeros((N, N), dtype=np.float64)
        X0, Y0 = rotate(X0, Y0, self.center[0], self.center[1], np.conj(self.jangle))
        x_condition = (X0 < self.center[0] - self.data["width"] / 2) | (X0 > self.center[0] + self.data["width"] / 2)
        y_condition = (Y0 < self.center[1] - self.data["height"] / 2) | (Y0 > self.center[1] + self.data["height"] / 2)
        val = (self.data["exterior value"] - self.data["interior value"])*((Y0-self.center[1])/(self.data['height']/2))**2 + self.data['interior value']
        val[x_condition | y_condition] = 0
        return val

    def triglissage(self, N, X0, Y0, startx, endx, topy, bottomy, startv, endv):
        val = np.zeros((N, N), dtype=np.float64)
        border_condition = (X0 <= startx) | (X0 > endx) | (Y0 < topy) | (Y0 > bottomy)
        val += ((1-np.cos(np.pi*((X0-startx)/(endx - startx))))/2)*(endv - startv) + startv
        val[border_condition] = 0
        return val

class slider:
    def __init__(self, name, pos, dimensions):

def rotate(x, y, cx, cy, jangle = 1, degangle = "not"):
    if not degangle == "not":
        jangle = np.cos(np.radians(degangle)) + 1j * np.sin(np.radians(degangle))
    x = x - cx
    y = y - cy
    jpos = x + 1j*y
    jpos = jpos*jangle
    return jpos.real+cx, jpos.imag+cy

#génération d'une onde: x0 et y0 les coordonnées du pic gaussien, sigma_x et y les largeurs gaussiennes,
def gaussian_wave(X, Y, dx, dy, x0 = 0.35, y0 = 0.5, sigma_x = 0.1, sigma_y = 0.1, kx = 80.0, ky = 0.0):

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
    global particle_mass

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

    Lx = (Nx-1)*dx
    Ly = (Ny-1)*dy

    Tx = (np.pi*px/Lx)**2/2
    Ty = (np.pi*py/Ly)**2/2

    T_eigenvalues = (Ty[:,None] + Tx[None,:])/particle_mass

    potential_phase = np.exp(-0.5j*V_int*dt) #phases à appliquer
    kinetic_phase = np.exp(-1j*T_eigenvalues*dt)

    psi = np.array(psi0, dtype = np.complex128, copy = True)
    norms = np.zeros(n_frames) # vérifier la norme

    norms[0] = np.sum(np.abs(psi) ** 2)*dx*dy
    full = np.zeros((Ny, Nx), dtype = np.float32)
    full[1:-1, 1:-1] = np.abs(psi)**2
    deltat = 0.0

    maxtheorique = np.max(full.flatten())

    #boucle temporelle
    for frame in range(1, n_frames):
        if Simulating:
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
            full = np.zeros((Ny, Nx), dtype = np.float32)
            full[1:-1, 1:-1] = density
            norms[frame] = np.sum(np.abs(psi) ** 2)*dx*dy
            render_simulation(full, maxtheorique)
            deltat += time.time()-bfr
            clock.tick(fps)
            await asyncio.sleep(0)

    frametimings = np.linspace(0, total_time, n_frames)
    return frametimings, norms

def do_gamechecks():
    global Simulating, potentiels
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            pygame.quit()
            exit()
        if event.type == pygame.MOUSEBUTTONDOWN:
            click = pygame.mouse.get_pos()
            for i, btn in enumerate(buttons):
                if btn.clickcheck(click):
                    if btn.action == "remove":
                        a = buttons.pop(i)
                    if btn.action == "startsim":
                        if Simulating:
                            Simulating = False
                        else:
                            Simulating = True

                    if not Simulating: #ajout des potentiels
                        for vname in Vtypes:
                            if btn.action == "add "+vname:
                                potin = False
                                for pot in potentiels:
                                    if pot.type == vname:
                                        potentiels.remove(pot)
                                        potin = True
                                if not potin:
                                    potentiels.append(Potentiel(vname, Vdefaults[vname][0], Vdefaults[vname][1]))
                                V = create_V()

def render_simulation(frame, maxx):
    screen.fill((0, 0, 0))
    global V
    couleurs_particule = [0,168,78]

    #générer les couleurs en fonction de la probabilité
    a = frame.copy().transpose()  # pour les densités endessous de maxx
    a[a>maxx] = maxx
    R = (couleurs_particule[0]*np.sqrt(a/maxx)).astype(int)
    G = (couleurs_particule[1]*np.sqrt(a/maxx)).astype(int)
    B = (couleurs_particule[2]*np.sqrt(a/maxx)).astype(int)

    extra = frame.copy().transpose() #Pour les densités qui dépassent maxx: aller jusqu'au blanc
    extra -= maxx
    extra[extra<0] = 0.0
    seuil = 2*maxx
    extra[extra>seuil] = seuil
    R += ((255-couleurs_particule[0])*(extra/seuil)).astype(int)
    G += ((255-couleurs_particule[1])*(extra/seuil)).astype(int)
    B += ((200-couleurs_particule[2])*(extra/seuil)).astype(int)

    #ajouter le potentiel
    vflip = V.transpose()
    vmax = np.max((np.max(V.flatten()), 1))
    B += (128*vflip/vmax).astype(int)
    R += (32*vflip/vmax).astype(int)
    B[B>255] = 255
    R[R>255] = 255
    G[G>255] = 255

    RGB = np.zeros((frame.shape[0], frame.shape[1], 3), dtype=np.uint8)
    RGB[:,:,0] = R
    RGB[:,:,1] = G
    RGB[:,:,2] = B

    surf = pygame.surfarray.make_surface(RGB)
    bigsurf = pygame.transform.smoothscale(surf, (simsize, simsize))
    screen.blit(bigsurf, sim_pos)
    for btn in buttons:
        btn.render()
    pygame.display.flip()
    pygame.display.update()

def create_V():
    global potentiels, N
    vsum = np.zeros((N, N), dtype = np.float64)
    for pot in potentiels:
        vsum += pot.contribution
    return vsum

#test avec un mur vertical
V.fill(0)
V = create_V()

btnactionlist = ["add wall", "add slope", "add coswall"]
brbsize = round(bottomright_squaresize + 2 * marginsize)
if orientation == "Landscape": #Calcul à la création du bouton plutôt qu'au début au cas ou je rajoute beaucoup de boutons
    tlbsize = round(min(topleft_squaresize + 2 * marginsize, (display_height / min_scrolling_buttons)))
    for i in range(3):
        buttons.append(button((255, 90*i, 0), (sim_pos[0]-marginsize-tlbsize, i*tlbsize), (tlbsize, tlbsize), action=btnactionlist[i]))
    buttons.append(button((0,255,0), (sim_pos[0]+marginsize+simsize, display_height/2-brbsize/8), (brbsize/2, brbsize/4), "startsim"))
else:
    tlbsize = round(min(topleft_squaresize + 2 * marginsize, (display_width / min_scrolling_buttons)))
    for i in range(3):
        buttons.append(button((255, 90*i, 0), (i*tlbsize, sim_pos[1]-marginsize-tlbsize), (tlbsize, tlbsize), action=btnactionlist[i]))
    buttons.append(button((0,255,0), (display_width/2-brbsize/4,sim_pos[1]+marginsize+simsize), (brbsize/2, brbsize/4), "startsim"))


psi = gaussian_wave(X, Y, dx, dy, kx = 0, sigma_x=0.03, sigma_y=0.03, x0 = 0.15)

total_time = 0.05 #valeur arbitraire

#initialisation des transformées de Fourier,
"Modifier en cas de changement de la taille de l'environnement pendant le jeu!!!!!"
#####
psi = np.array(psi, dtype=np.complex128, copy=True)
transform = DST2Numpy(psi.shape)

async def main():
    global V
    while True:
        if Simulating:
            times, norms = await evolve_density(V, psi, dx, dy, total_time, substeps_per_frame = 1, playback_duration = 15)
        else:
            V = create_V()
            bigpsi = np.zeros((psi.shape[0]+2, psi.shape[1]+2))
            bigpsi[1:-1, 1:-1]=np.abs(psi)**2
            render_simulation(bigpsi, np.max(bigpsi.flatten()))
            do_gamechecks()
        await asyncio.sleep(0)

asyncio.run(main())

"A faire: modifier loading.tmpl pour faire un bon écran de chargement qui va avec le reste de l'interface, puis ajouter --template loading.tmpl dana la compilation"

#Compilation sans besoin de cliquer:
# pygbag --ume_block 0 Simulation
# (Changer l'IP si besoin)

#Compiler en ZIP:
#pygbag --ume_block 0 --archive Simulation\main.py
