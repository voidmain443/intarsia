"""Markup, style and script of the animation player (internal).

The animation itself is declarative SVG (SMIL) and plays without any script. The player
only takes over the clock: it pauses the SVG's own timeline and sets its time, which
gives play / pause, seeking and speed. It reads numbers from attributes and writes text
with ``textContent``; no data becomes markup or code.
"""

from __future__ import annotations

__all__ = ["BAR", "CSS", "REDUCED_MOTION", "SCRIPT"]

# Inside the SVG: people who asked for less motion get the plain map.
REDUCED_MOTION = "@media (prefers-reduced-motion:reduce){.ia-dots,.ia-head{display:none}}"

CSS = """\
.intarsia-diagram[data-intarsia-playing] .ia-dots,.intarsia-diagram[data-intarsia-playing] .ia-head\
{display:inline}
.intarsia-diagram .ia-dots{pointer-events:none}
.intarsia-diagram .ia-bar{display:flex;align-items:center;gap:10px;margin-top:8px;\
line-height:1.3;color:var(--ia-tip-bg);text-align:left;\
font:12px system-ui,-apple-system,'Segoe UI',Roboto,'Helvetica Neue',Arial,sans-serif}
.intarsia-diagram .ia-bar[hidden]{display:none}
.intarsia-diagram .ia-bar button,.intarsia-diagram .ia-bar select{font:inherit;color:inherit;\
background:transparent;border:1px solid currentColor;border-radius:5px;padding:3px 9px;\
cursor:pointer}
.intarsia-diagram .ia-bar button{min-width:58px}
.intarsia-diagram .ia-bar .ia-seek{flex:1 1 120px;min-width:80px;accent-color:var(--ia-accent)}
.intarsia-diagram .ia-bar .ia-clock{font-variant-numeric:tabular-nums;white-space:nowrap;\
min-width:118px;text-align:right}
.intarsia-diagram .ia-bar label{display:flex;align-items:center;gap:5px;white-space:nowrap}
"""

BAR = """\
<div class="ia-bar" hidden>
<button type="button" class="ia-play" aria-pressed="true">Pause</button>
<input type="range" class="ia-seek" min="0" max="1000" step="1" value="0" \
aria-label="Position in the animation">
<output class="ia-clock" aria-label="Log time"></output>
<label>Speed <select class="ia-speed">
<option value="0.25">0.25\u00d7</option><option value="0.5">0.5\u00d7</option>
<option value="1" selected>1\u00d7</option><option value="2">2\u00d7</option>
<option value="4">4\u00d7</option></select></label>
</div>
"""

SCRIPT = r"""(function(){
"use strict";
var roots=document.querySelectorAll(
'.intarsia-diagram[data-intarsia-root~="animation"]:not([data-intarsia-playing])');
Array.prototype.forEach.call(roots,function(root){
var svg=root.querySelector('svg');var bar=root.querySelector('.ia-bar');
if(!svg||!bar||!svg.pauseAnimations||!svg.setCurrentTime){return;}
function num(name){return parseFloat(root.getAttribute('data-ia-'+name));}
var total=num('total'),lead=num('lead'),rate=num('rate'),origin=num('origin'),span=num('span');
var mode=root.getAttribute('data-ia-mode');
if(!(total>0)){return;}
var play=bar.querySelector('.ia-play'),seek=bar.querySelector('.ia-seek');
var clock=bar.querySelector('.ia-clock'),speed=bar.querySelector('.ia-speed');
if(!play||!seek||!clock||!speed){return;}
root.setAttribute('data-intarsia-playing','');
var calm=window.matchMedia&&window.matchMedia('(prefers-reduced-motion: reduce)').matches;
var t=0,playing=!calm,last=null,factor=1;
svg.pauseAnimations();
function two(n){return (n<10?'0':'')+n;}
function label(){var s=Math.min(Math.max((t-lead)*rate,0),span);
if(mode==='absolute'){var d=new Date((origin+s)*1000);
return d.getUTCFullYear()+'-'+two(d.getUTCMonth()+1)+'-'+two(d.getUTCDate())+' '+
two(d.getUTCHours())+':'+two(d.getUTCMinutes());}
var days=Math.floor(s/86400),h=Math.floor(s%86400/3600),m=Math.floor(s%3600/60);
return '+'+(days?days+'d ':'')+two(h)+':'+two(m)+':'+two(Math.floor(s%60));}
function render(){svg.setCurrentTime(t);seek.value=String(Math.round(t/total*1000));
clock.textContent=label();}
function button(){play.textContent=playing?'Pause':'Play';
play.setAttribute('aria-pressed',playing?'true':'false');}
function frame(now){if(!playing){last=null;return;}
if(last!==null){t+=Math.min((now-last)/1000,0.1)*factor;if(t>=total){t=t%total;}}
last=now;render();window.requestAnimationFrame(frame);}
play.addEventListener('click',function(){playing=!playing;button();
if(playing){last=null;window.requestAnimationFrame(frame);}});
seek.addEventListener('input',function(){t=Math.min(seek.value/1000*total,total-0.001);
last=null;render();});
speed.addEventListener('change',function(){factor=parseFloat(speed.value)||1;});
bar.hidden=false;button();render();
if(playing){window.requestAnimationFrame(frame);}
});
})();"""
