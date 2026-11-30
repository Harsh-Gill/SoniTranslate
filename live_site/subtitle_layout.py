"""Bounded captions, independent of ASR chunk size. No provider dependencies."""
import math
import re
import unicodedata
from pathlib import Path

MAX_LINE = 42
MAX_SECONDS = 7.0


def clusters(text):
    result=[]
    for char in text:
        if result and (unicodedata.category(char).startswith('M') or char == '\u200d' or result[-1].endswith('\u200d') or 'VIRAMA' in unicodedata.name(result[-1][-1],'')):
            result[-1] += char
        else:
            result.append(char)
    return result


def wrap(text):
    """Wrap conservatively by Unicode code points; never cut combining clusters."""
    lines=[]; line=''
    for token in re.findall(r'\S+',text):
        if len(token)>MAX_LINE:
            if line:lines.append(line);line=''
            for cluster in clusters(token):
                if len(line)+len(cluster)>MAX_LINE:
                    if not line:raise ValueError('A grapheme exceeds the subtitle line limit')
                    lines.append(line);line=''
                line+=cluster
        elif line and len(line)+1+len(token)>MAX_LINE:
            lines.append(line);line=token
        else:
            line += (' ' if line else '')+token
    if line:lines.append(line)
    return lines


def compact(text):
    return re.sub(r'\s+','',text)


def split_captions(segments):
    """Divide a large window without dropping/rewording text.

    Text-weighted windows are provisional. In the narration pipeline each
    resulting caption is synthesized separately, and assembly sets its real
    speech end. Repairing an existing SRT alone gives estimated internal timing.
    """
    output=[]
    def split(segment,text,start,end):
        lines=wrap(text)
        if len(lines)<=2 and end-start<=6.0:
            output.append(dict(segment,start=start,end=end,text='\n'.join(lines),caption_bounded=True))
            return
        boundaries=[m.start() for m in re.finditer(r'\s+',text)]
        middle=len(text)/2
        # Prefer a sentence/phrase boundary near the middle; otherwise a word boundary.
        phrases=[i for i in boundaries if i>0 and text[i-1] in '.!?।,;:，。！？' and .3*len(text)<=i<=.7*len(text)]
        choices=phrases or boundaries
        if choices:
            cut=min(choices,key=lambda i:abs(i-middle))
            left,right=text[:cut].strip(),text[cut:].strip()
        else:
            units=clusters(text)
            if len(units)<2:
                output.append(dict(segment,start=start,end=min(end,start+6),text=text,caption_bounded=True));return
            cut=max(1,len(units)//2);left,right=''.join(units[:cut]),''.join(units[cut:])
        if not left or not right:raise ValueError('Cannot segment subtitle text')
        point=start+(end-start)*len(compact(left))/(len(compact(left))+len(compact(right)))
        split(segment,left,start,point);split(segment,right,point,end)
    for group_id, original in enumerate(segments):
        segment=dict(original,caption_group=group_id,caption_window_start=original["start"],caption_window_end=original["end"])
        text=' '.join(str(segment.get('text','')).split())
        if not text:continue
        start,end=float(segment['start']),float(segment['end'])
        if not math.isfinite(start+end) or start<0 or end<=start:raise ValueError('Invalid caption time range')
        split(segment,text,start,end)
    if compact(''.join(s.get('text','') for s in segments)) != compact(''.join(s['text'] for s in output)):
        raise ValueError('Subtitle segmentation changed the text')
    validate(output)
    return output


def validate(captions):
    previous=-1
    for cue in captions:
        start,end=round(cue['start']*1000),round(cue['end']*1000)
        lines=cue['text'].splitlines()
        if start<previous or end<=start or end-start>7000:
            raise ValueError('Subtitle timing fails readability limits')
        if not 1<=len(lines)<=2 or any(len(line)>MAX_LINE for line in lines):
            raise ValueError('Subtitle text exceeds two lines of 42 characters')
        previous=end


def write_srt(captions,path):
    validate(captions)
    def stamp(seconds):
        ms=round(seconds*1000);s,ms=divmod(ms,1000);m,s=divmod(s,60);h,m=divmod(m,60)
        return f'{h:02}:{m:02}:{s:02},{ms:03}'
    text='\n\n'.join(f"{i}\n{stamp(c['start'])} --> {stamp(c['end'])}\n{c['text']}" for i,c in enumerate(captions,1))+'\n'
    target=Path(path);temporary=target.with_name('.'+target.name+'.tmp');temporary.write_text(text,encoding='utf-8');temporary.replace(target)


def allocate_speech_windows(captions, durations, max_speed=1.5):
    """Redistribute time only inside the original narration window using measured speech.

    Short caption estimates must not create artificial overruns when their
    neighbouring captions have spare time. Impossible groups still need rephrasing.
    """
    if len(captions)!=len(durations):raise ValueError('Caption duration count mismatch')
    output=[dict(c) for c in captions]
    groups={}
    for i,c in enumerate(captions):
        groups.setdefault(c.get('caption_group',i),[]).append(i)
    for indices in groups.values():
        first=captions[indices[0]]
        start=float(first.get('caption_window_start',first['start']))
        end=float(first.get('caption_window_end',captions[indices[-1]]['end']))
        gap=.05
        room=end-start-gap*(len(indices)-1)
        minimum=[max(.08,float(durations[i])/max_speed+.025) for i in indices]
        if room<=0 or sum(minimum)>room or max(minimum)>6.95:continue
        slots=minimum[:];remaining=min(room,6.95*len(indices))-sum(slots)
        # Bounded water filling: measured duration decides the allocation.
        for _ in range(len(indices)+1):
            eligible=[k for k,x in enumerate(slots) if x<6.95-1e-9]
            if remaining<1e-9 or not eligible:break
            total=sum(float(durations[indices[k]]) for k in eligible) or len(eligible)
            used=0
            for k in eligible:
                weight=float(durations[indices[k]])/total if total else 1/len(eligible)
                extra=min(6.95-slots[k],remaining*weight)
                slots[k]+=extra;used+=extra
            remaining-=used
        spare=max(0,room-sum(slots))/len(indices)
        cursor=start
        for k,i in enumerate(indices):
            output[i]['start']=cursor
            output[i]['end']=cursor+slots[k]
            cursor+=slots[k]+gap+spare
    return output
