"""Conservative fixed-tempo kick-grid estimation for electronic preview clips."""
from dataclasses import dataclass
import math

import numpy as np
from scipy import signal
import soundfile as sf


@dataclass(frozen=True)
class Grid:
    bpm: float
    anchor: float
    periodicity: float
    phase_strength: float


def estimate(path):
    # Only analyze a bounded window surrounding the location used for lab previews.
    with sf.SoundFile(path) as src:
        sr = src.samplerate
        if src.channels not in (1, 2) or not 8000 <= sr <= 192000:
            raise ValueError('Unsupported audio format for beat estimation')
        n = min(src.frames, 52 * sr)
        offset = (src.frames - n) // 2
        if n < 24 * sr:
            raise ValueError('Need at least 24 seconds for automatic beat estimation')
        src.seek(offset)
        mono = src.read(n,dtype='float32',always_2d=True).mean(axis=1)

    if not np.isfinite(mono).all():
        raise ValueError('Nonfinite samples')
    g = math.gcd(sr, 8000)
    x = signal.resample_poly(mono,8000//g,sr//g)
    # Kick emphasis; forward/backward filtering avoids adding synthetic phase delay.
    x = signal.sosfiltfilt(signal.butter(2,(38,165),btype='bandpass',fs=8000,output='sos'),x)
    hop = 40
    clock = 8000 / hop
    energy = np.sqrt(np.mean(x[:len(x)//hop*hop].reshape(-1,hop)**2,axis=1))
    if np.max(energy) < .002:
        raise ValueError('No clear low-frequency beat')
    # Compare against a short lag to emphasize transients rather than sustained bass.
    log = np.log1p(energy / max(.001, np.percentile(energy,33)))
    onset = np.maximum(0,log[4:] - log[:-4])
    onset = np.minimum(onset,np.percentile(onset,99.5))
    y = onset - onset.mean()
    ac = signal.correlate(y,y,method='fft')[len(y)-1:]
    if ac[0] < 1e-6:
        raise ValueError('No repeating beat transients')
    ac = ac / ac[0]
    # Intentionally not an all-genre beat tracker or downbeat/phrase detector.
    lo,hi = int(clock*60/155),math.ceil(clock*60/95)
    peaks,_ = signal.find_peaks(ac[:hi+2])
    options = [i for i in peaks if lo<=i<=hi]
    if not options:
        raise ValueError('No periodic kick in the 95–155 BPM pilot range')
    def score(i): return ac[i] + .45*ac[2*i] + .25*ac[3*i]
    lag = max(options,key=score)
    if ac[lag] < .18 or ac[2*lag] < .13:
        raise ValueError('Beat periodicity is too weak')
    if any(abs(q-lag)>5 and score(q) >= .92*score(lag) for q in options):
        raise ValueError('More than one plausible tempo')
    # A few milliseconds of lag quantization per beat can accumulate over
    # 52 seconds. Fit the beat frequency against the entire onset envelope.
    # Tapering keeps transients at either end from dominating that fit.
    nfft=1 << (len(y)*24-1).bit_length()
    freqs=np.fft.rfftfreq(nfft,d=1/clock)
    spectrum=np.abs(np.fft.rfft(y*np.hanning(len(y)),nfft))
    coarse=clock/lag
    options=np.flatnonzero((freqs>=coarse-.045)&(freqs<=coarse+.045))
    k=options[np.argmax(spectrum[options])]
    l,c,r=spectrum[k-1:k+2]
    denom=l-2*c+r
    delta=float(np.clip(.5*(l-r)/denom,-.5,.5)) if denom<0 else 0.
    period=1/((k+delta)*clock/nfft)
    bpm=60/period
    if not 95 <= bpm <= 155:
        raise ValueError('Estimated tempo is outside the 95–155 BPM pilot range')

    # Estimate the phase of the *strong* kick transients, suppressing several
    # weaker subdivisions that otherwise cancel the beat's circular mean.
    ids,_=signal.find_peaks(onset,height=max(.03,np.percentile(onset,91)),distance=int(clock*.12))
    if len(ids)<20:
        raise ValueError('Too few kick onsets')
    times=(ids+4.5)/clock
    phasors=np.exp(2j*np.pi*times/period)
    weights=onset[ids]**2
    overall=np.average(phasors,weights=weights)
    if abs(overall)<.40:
        raise ValueError('Kick onsets do not share a stable beat phase')
    for group in np.array_split(np.arange(len(times)),3):
        local=np.average(phasors[group],weights=weights[group])
        if abs(local)<.34 or abs(np.angle(local/overall))>.65:
            raise ValueError('Beat phase drifts across the preview window')
    phase=float(np.angle(overall)/(2*np.pi)*period % period)
    anchor=offset/sr+phase
    return Grid(round(float(bpm),5),round(anchor,6),float(ac[lag]),float(abs(overall)))
