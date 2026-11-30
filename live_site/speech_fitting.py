"""Measured, bounded regeneration of only the narration that does not fit."""
from subtitle_layout import allocate_speech_windows, clusters, wrap, compact
import re


def borrow_neighbouring_time(segments, durations, video_seconds, max_speed=1.5, max_shift=1.0):
    """Fit narration into nearby spare time without losing words or moving a cue over 1s."""
    if not segments:return []
    minimum=[max(.08,seconds/max_speed+.025) for seconds in durations]
    if max(minimum)>6.95:return segments
    latest=[0.0]*len(segments);next_start=video_seconds+.05
    for i in range(len(segments)-1,-1,-1):
        cue=segments[i]
        latest[i]=min(cue['start']+max_shift,cue['end']+max_shift-minimum[i],next_start-.05-minimum[i])
        if latest[i]<max(0,cue['start']-max_shift)-1e-9:return segments
        next_start=latest[i]
    starts=[];previous_end=-.05
    for cue,seconds,last in zip(segments,minimum,latest):
        lower=max(0,cue['start']-max_shift,previous_end+.05)
        if lower>last+1e-9:return segments
        start=min(max(cue['start'],lower),last);starts.append(start);previous_end=start+seconds
    result=[]
    for i,(cue,start,seconds) in enumerate(zip(segments,starts,minimum)):
        boundary=starts[i+1]-.05 if i+1<len(starts) else video_seconds
        end=min(start+6.95,boundary,max(cue['end'],start+seconds))
        if end<start+seconds-1e-9:return segments
        result.append(dict(cue,start=start,end=end))
    return result


def split_measured_caption(cue):
    text=' '.join(cue['text'].split())
    boundaries=[match.start() for match in re.finditer(r'\s+',text)]
    if boundaries:
        cut=min(boundaries,key=lambda index:abs(index-len(text)/2))
        left,right=text[:cut].strip(),text[cut:].strip()
    else:
        units=clusters(text)
        if len(units)<2:return [cue]
        cut=len(units)//2;left,right=''.join(units[:cut]),''.join(units[cut:])
    if not left or not right:return [cue]
    fraction=len(compact(left))/(len(compact(left))+len(compact(right)))
    point=cue['start']+(cue['end']-cue['start'])*fraction
    return [dict(cue,text='\n'.join(wrap(left)),end=point),dict(cue,text='\n'.join(wrap(right)),start=point)]


def regenerate_overlong(segments, audio_files, duration, rephrase, synthesize,
                        progress=lambda message: None, max_speed=1.5, max_rounds=3, video_seconds=None):
    segments = [dict(s) for s in segments]
    audio_files = list(audio_files)
    video_seconds=video_seconds if video_seconds is not None else (segments[-1]["end"] if segments else 0)
    # Character counts cannot predict every language's natural speaking time.
    # Resynthesize only a measured long cue as smaller captions, preserving words.
    for split_pass in range(2):
        replacements={}
        for index,(cue,path) in enumerate(zip(segments,audio_files)):
            if duration(path)>6.9*max_speed:
                children=split_measured_caption(cue)
                if len(children)>1:replacements[index]=children
        if not replacements:break
        progress(f'Resegmenting & regenerating {len(replacements)} long narration clips')
        children=[child for group in replacements.values() for child in group]
        generated=list(synthesize(children,-1-split_pass))
        if len(generated)!=len(children):raise ValueError('Regenerated caption count mismatch')
        paths=iter(generated)
        new_segments=[];new_audio=[]
        for index,(cue,path) in enumerate(zip(segments,audio_files)):
            for child in replacements.get(index,[cue]):
                new_segments.append(child);new_audio.append(next(paths) if index in replacements else path)
        if next(paths,None) is not None:raise ValueError('Extra regenerated caption audio')
        segments,audio_files=new_segments,new_audio
    for attempt in range(max_rounds):
        durations = [duration(path) for path in audio_files]
        segments = allocate_speech_windows(segments, durations, max_speed=max_speed)
        overlong = [i for i, (s, seconds) in enumerate(zip(segments, durations))
                    if seconds > (s['end'] - s['start']) * max_speed + .001]
        if not overlong:
            return segments, audio_files
        borrowed=borrow_neighbouring_time(segments,durations,video_seconds,max_speed)
        if all(seconds <= (cue['end']-cue['start'])*max_speed for cue,seconds in zip(borrowed,durations)):
            progress('Fitting speech into nearby spare time (at most 1 second)')
            return borrowed,audio_files
        progress(f'Rephrasing & regenerating {len(overlong)} overlong segments (pass {attempt + 1}/{max_rounds})')
        corrected = rephrase(segments, durations, attempt)
        changed = [i for i in overlong if corrected[i].get('text') != segments[i].get('text')]
        if changed:
            replacements = synthesize([corrected[i] for i in changed], attempt)
            if len(replacements) != len(changed):
                raise ValueError('Regenerated speech count does not match corrected segments')
            for i, path in zip(changed, replacements):
                segments[i] = corrected[i]
                audio_files[i] = path
    # Assembly retains its final hard-cap guard if meaning cannot be fitted.
    durations=[duration(p) for p in audio_files]
    allocated=allocate_speech_windows(segments,durations,max_speed=max_speed)
    return borrow_neighbouring_time(allocated,durations,video_seconds,max_speed),audio_files
