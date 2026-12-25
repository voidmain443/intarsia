"""The interactive HTML form of a diagram: the same SVG, plus a small script.

One self-contained string: no network requests, no external fonts or libraries. The SVG
is the static picture, so it is what shows where scripts do not run. Everything that
comes from data (labels, numbers) travels as escaped text in SVG attributes; the script
reads attributes and writes ``textContent``, never markup, so a label cannot become code.
"""

from __future__ import annotations

import hashlib
import html
from collections.abc import Sequence

from intarsia.viz._color import parse_color, readable_text_color
from intarsia.viz._scene import Scene
from intarsia.viz._svg import render_svg

__all__ = ["InteractiveDiagram", "fragment", "page", "render_html"]

_CSS = """\
.intarsia-diagram{position:relative;display:inline-block;max-width:100%;line-height:0;\
vertical-align:top}
.intarsia-diagram>svg{max-width:100%;height:auto;display:block}
.intarsia-diagram[data-intarsia-ready]>svg{touch-action:none;cursor:grab;-webkit-user-select:none;\
user-select:none}
.intarsia-diagram[data-intarsia-ready]>svg.ia-drag{cursor:grabbing}
.intarsia-diagram[data-intarsia-ready] [data-ia-role]{cursor:pointer}
.intarsia-diagram [data-ia-role]:focus{outline:none}
.intarsia-diagram [data-ia-role]:focus-visible{outline:2px solid var(--ia-accent);\
outline-offset:2px;border-radius:4px}
.intarsia-diagram>svg:focus-visible{outline:2px solid var(--ia-accent);outline-offset:-2px}
.intarsia-diagram .ia-dim{opacity:.14}
.intarsia-diagram .ia-hit{stroke:#000;stroke-opacity:0;fill:none;pointer-events:stroke}
.intarsia-diagram .ia-tip{position:absolute;left:0;top:0;z-index:2;pointer-events:none;\
box-sizing:border-box;max-width:min(280px,90%);padding:7px 9px;border-radius:6px;\
background:var(--ia-tip-bg);color:var(--ia-tip-fg);\
font:12px/1.4 system-ui,-apple-system,'Segoe UI',Roboto,'Helvetica Neue',Arial,\
'Apple SD Gothic Neo','Malgun Gothic','Noto Sans KR',sans-serif;\
box-shadow:0 2px 10px rgba(0,0,0,.22);white-space:pre-wrap;overflow-wrap:anywhere}
.intarsia-diagram .ia-tip[hidden]{display:none}
.intarsia-diagram .ia-hint{position:absolute;left:50%;top:10px;transform:translateX(-50%);\
z-index:3;pointer-events:none;padding:4px 11px;border-radius:13px;white-space:nowrap;\
background:var(--ia-tip-bg);color:var(--ia-tip-fg);opacity:.92;\
font:12px/1.4 system-ui,-apple-system,'Segoe UI',Roboto,'Helvetica Neue',Arial,sans-serif}
.intarsia-diagram .ia-tip-h{font-weight:600}
.intarsia-diagram .ia-tip-r{display:flex;gap:12px;justify-content:space-between;opacity:.92}
.intarsia-diagram .ia-tip-r>span:last-child{font-variant-numeric:tabular-nums;text-align:right}
.intarsia-diagram .ia-tip-p{margin-top:3px;font-size:11px;opacity:.7}
@media (prefers-reduced-motion:no-preference){\
.intarsia-diagram [data-ia-role]{transition:opacity .12s}}
"""

# The script finds every diagram on the page that is not set up yet. It keeps no global
# state and builds no selector, markup or code from data.
_SCRIPT = r"""(function(){
"use strict";
var roots=document.querySelectorAll(
'.intarsia-diagram[data-intarsia-root~="diagram"]:not([data-intarsia-ready])');
Array.prototype.forEach.call(roots,function(root){
var svg=root.querySelector('svg');var tip=root.querySelector('.ia-tip');
if(!svg||!tip||!svg.viewBox||!svg.viewBox.baseVal){return;}
root.setAttribute('data-intarsia-ready','');
var NS='http://www.w3.org/2000/svg';
var base=svg.viewBox.baseVal;var home=[base.x,base.y,base.width,base.height];
var vb=home.slice();
var items=Array.prototype.slice.call(svg.querySelectorAll('[data-ia-role]'));
var pinned=null,shown=null;
function attr(el,name){return el.getAttribute('data-ia-'+name);}
function setView(){svg.setAttribute('viewBox',vb.join(' '));}
function point(cx,cy){var r=svg.getBoundingClientRect();
return [vb[0]+(cx-r.left)/r.width*vb[2],vb[1]+(cy-r.top)/r.height*vb[3]];}
function zoom(factor,cx,cy){var w=Math.min(Math.max(vb[2]*factor,home[2]/24),home[2]*3);
var k=w/vb[2];var p=point(cx,cy);
vb=[p[0]-(p[0]-vb[0])*k,p[1]-(p[1]-vb[1])*k,w,vb[3]*k];setView();}
function center(){var r=svg.getBoundingClientRect();return [r.left+r.width/2,r.top+r.height/2];}
function related(el){var role=attr(el,'role');var out=[];
if(role==='node'){var key=attr(el,'key');var ends=[];
items.forEach(function(i){if(attr(i,'role')!=='node'&&key!==null&&(attr(i,'from')===key||
attr(i,'to')===key)){out.push(i);ends.push(attr(i,'from'),attr(i,'to'));}});
items.forEach(function(i){if(i===el||(attr(i,'role')==='node'&&ends.indexOf(attr(i,
'key'))>=0)){out.push(i);}});
}else{var f=attr(el,'from'),t=attr(el,'to');
items.forEach(function(i){var r=attr(i,'role');
if(i===el||(r==='node'&&(attr(i,'key')===f||attr(i,'key')===t))||(r!=='node'&&attr(i,
'from')===f&&attr(i,'to')===t)){out.push(i);}});}
return out;}
function emphasize(el){var keep=el?related(el):null;
items.forEach(function(i){if(keep&&keep.indexOf(i)<0){i.classList.add('ia-dim');}else{
i.classList.remove('ia-dim');}});}
function line(cls,a,b){var d=document.createElement('div');d.className=cls;
if(b===undefined){d.textContent=a;}else{var x=document.createElement('span');x.textContent=a;
var y=document.createElement('span');y.textContent=b;d.appendChild(x);d.appendChild(y);}
return d;}
function fill(el){while(tip.firstChild){tip.removeChild(tip.firstChild);}
var label=attr(el,'label');if(label){tip.appendChild(line('ia-tip-h',label));}
var rows=[];try{rows=JSON.parse(attr(el,'info')||'[]');}catch(e){rows=[];}
if(Array.isArray(rows)){rows.forEach(function(r){if(Array.isArray(r)&&r.length===2){
tip.appendChild(line('ia-tip-r',String(r[0]),String(r[1])));}});}
if(pinned===el){tip.appendChild(line('ia-tip-p',
'pinned \u00b7 click again or press Esc to release'));}
return tip.firstChild!==null;}
function place(cx,cy){var r=root.getBoundingClientRect();var w=tip.offsetWidth,
h=tip.offsetHeight;var el=shown,avoid=[],a;
if(el&&attr(el,'role')==='node'){a=el.getBoundingClientRect();avoid.push(a);}
else{a={left:cx-12,top:cy-12,right:cx+12,bottom:cy+12};avoid.push(a);
if(el){related(el).forEach(function(i){
if(attr(i,'role')!=='edge'){avoid.push(i.getBoundingClientRect());}});}}
var g=10,W=document.documentElement.clientWidth,H=document.documentElement.clientHeight;
var spots=[[a.right+g,a.top],[a.left-w-g,a.top],[a.left,a.bottom+g],[a.left,a.top-h-g],
[a.right+g,a.bottom+g],[a.left-w-g,a.bottom+g],[a.right+g,a.top-h-g],[a.left-w-g,a.top-h-g]];
var best=null,cost=Infinity;
spots.forEach(function(p){var x=Math.min(Math.max(p[0],4),Math.max(4,W-w-4));
var y=Math.min(Math.max(p[1],4),Math.max(4,H-h-4));var k=0;
avoid.forEach(function(b){var ox=Math.min(x+w,b.right)-Math.max(x,b.left);
var oy=Math.min(y+h,b.bottom)-Math.max(y,b.top);if(ox>0&&oy>0){k+=ox*oy;}});
if(k<cost){cost=k;best=[x,y];}});
tip.style.transform='translate('+Math.round(best[0]-r.left)+'px,'+Math.round(best[1]-r.top)+
'px)';}
function show(el,cx,cy){shown=el;emphasize(el);
if(fill(el)){tip.hidden=false;place(cx,cy);}else{tip.hidden=true;}}
function anchor(el){var r=el.getBoundingClientRect();return [r.left+r.width/2,r.top+r.height/2];
}
function hide(){shown=null;
if(pinned){var a=anchor(pinned);show(pinned,a[0],a[1]);}else{emphasize(null);tip.hidden=true;}}
function pin(el){if(pinned===el){pinned=null;}else{pinned=el;}
items.forEach(function(i){i.setAttribute('aria-pressed',i===pinned?'true':'false');});
if(pinned){var a=anchor(pinned);show(pinned,a[0],a[1]);}else{hide();}}
items.forEach(function(el){
var title=null;for(var c=el.firstElementChild;c;c=c.nextElementSibling){
if(c.tagName.toLowerCase()==='title'){title=c;break;}}
var name=attr(el,'label')||'';var rows=[];try{rows=JSON.parse(attr(el,'info')||'[]');}catch(e){
rows=[];}
if(Array.isArray(rows)){rows.forEach(function(r){if(Array.isArray(r)&&r.length===2){
name+=', '+r[0]+' '+r[1];}});}
if(title){el.removeChild(title);}
if(attr(el,'role')==='label'){return;}
el.setAttribute('tabindex','0');el.setAttribute('role','button');el.setAttribute('aria-pressed',
'false');
if(name){el.setAttribute('aria-label',name);}
if(attr(el,'role')==='edge'){var path=el.querySelector('path');
if(path){var hit=document.createElementNS(NS,'path');hit.setAttribute('d',
path.getAttribute('d'));
hit.setAttribute('class','ia-hit');hit.setAttribute('stroke-width','14');el.appendChild(hit);}}
el.addEventListener('pointerenter',function(e){if(!pinned&&e.pointerType!=='touch'){show(el,
e.clientX,e.clientY);}});
el.addEventListener('pointermove',function(e){if(!pinned&&shown===el&&e.pointerType!=='touch'){
place(e.clientX,e.clientY);}});
el.addEventListener('pointerleave',function(){if(!pinned&&shown===el){hide();}});
el.addEventListener('focus',function(){if(!pinned){var a=anchor(el);show(el,a[0],a[1]);}});
el.addEventListener('blur',function(){if(!pinned&&shown===el){hide();}});
el.addEventListener('keydown',function(e){if(e.key==='Enter'||e.key===' '){e.preventDefault();
e.stopPropagation();pin(el);}});
el.addEventListener('click',function(e){if(moved){return;}e.stopPropagation();pin(el);});
});
var pointers={},moved=false,start=null,gap=0;
function count(){return Object.keys(pointers).length;}
function spread(){var k=Object.keys(pointers);var a=pointers[k[0]],b=pointers[k[1]];
return [Math.hypot(a[0]-b[0],a[1]-b[1]),(a[0]+b[0])/2,(a[1]+b[1])/2];}
svg.addEventListener('pointerdown',function(e){if(e.pointerType==='mouse'&&e.button!==0){return;
}
pointers[e.pointerId]=[e.clientX,e.clientY];
if(count()===1){moved=false;start=[e.clientX,e.clientY];}else if(count()===2){gap=spread()[0];
moved=true;}});
svg.addEventListener('pointermove',function(e){if(!(e.pointerId in pointers)){return;}
var last=pointers[e.pointerId];pointers[e.pointerId]=[e.clientX,e.clientY];
if(count()===1){if(!moved&&Math.hypot(e.clientX-start[0],e.clientY-start[1])<4){
pointers[e.pointerId]=last;return;}
if(!moved){moved=true;svg.classList.add('ia-drag');try{svg.setPointerCapture(e.pointerId);}
catch(x){}}
var r=svg.getBoundingClientRect();
vb[0]-=(e.clientX-last[0])/r.width*vb[2];vb[1]-=(e.clientY-last[1])/r.height*vb[3];setView();
}else if(count()===2){var s=spread();if(gap>0&&s[0]>0){zoom(gap/s[0],s[1],s[2]);}gap=s[0];}});
function release(e){if(!(e.pointerId in pointers)){return;}delete pointers[e.pointerId];
if(count()===0){svg.classList.remove('ia-drag');setTimeout(function(){moved=false;},0);}}
svg.addEventListener('pointerup',release);svg.addEventListener('pointercancel',release);
var hinted=false;
function hint(){if(hinted){return;}hinted=true;var d=document.createElement('div');
d.className='ia-hint';
d.textContent=(/Mac|iPhone|iPad/.test(navigator.platform||'')?'\u2318':'Ctrl')+
' + scroll to zoom';root.appendChild(d);
setTimeout(function(){if(d.parentNode){d.parentNode.removeChild(d);}},2600);}
svg.addEventListener('wheel',function(e){
if(!(e.ctrlKey||e.metaKey)){hint();return;}
e.preventDefault();var d=e.deltaY*(e.deltaMode===1?16:1);
var k=(e.ctrlKey&&d!==Math.round(d))?0.012:0.0022;
zoom(Math.exp(Math.max(-60,Math.min(60,d))*k),e.clientX,e.clientY);},{passive:false});
svg.addEventListener('dblclick',function(e){e.preventDefault();vb=home.slice();setView();});
svg.addEventListener('click',function(){if(!moved&&pinned){pin(pinned);}});
svg.setAttribute('tabindex','0');
root.addEventListener('keydown',function(e){
if(/^(INPUT|SELECT|BUTTON|TEXTAREA)$/.test(e.target.tagName)){return;}
var c=center();var step=vb[2]*0.08;
if(e.key==='Escape'){if(pinned){pin(pinned);}}
else if(e.key==='+'||e.key==='='){zoom(1/1.25,c[0],c[1]);}
else if(e.key==='-'||e.key==='_'){zoom(1.25,c[0],c[1]);}
else if(e.key==='0'){vb=home.slice();setView();}
else if(e.key==='ArrowLeft'){vb[0]-=step;setView();}
else if(e.key==='ArrowRight'){vb[0]+=step;setView();}
else if(e.key==='ArrowUp'){vb[1]-=step;setView();}
else if(e.key==='ArrowDown'){vb[1]+=step;setView();}
else{return;}
e.preventDefault();});
});
})();"""


def _colors(scene: Scene) -> tuple[str, str]:
    """Tooltip background and text: the opposite of the scene's background."""
    background = scene.background if isinstance(scene.background, str) else "#ffffff"
    color = parse_color(background)
    light = 0.2126 * color.r + 0.7152 * color.g + 0.0722 * color.b > 0.5
    tip = "#202124" if light else "#f4f4f4"
    return tip, readable_text_color(tip)


def page(body: str, *, title: str, background: str = "#ffffff") -> str:
    """A complete HTML document around a fragment."""
    return (
        '<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{html.escape(title)}</title>\n"
        f"<style>html,body{{margin:0;background:{html.escape(background)}}}"
        "body{padding:16px;text-align:center}</style>\n"
        f"</head>\n<body>\n{body}</body>\n</html>\n"
    )


def fragment(
    scene: Scene,
    svg: str | None = None,
    *,
    kinds: Sequence[str] = ("diagram",),
    attributes: Sequence[tuple[str, str]] = (),
    inner: str = "",
    css: str = "",
    scripts: Sequence[str] = (),
) -> str:
    """The interactive fragment around the SVG of a scene.

    ``svg`` replaces the scene's own SVG (it must come from ``render_svg(scene, ...,
    metadata=True)``, possibly with additions). ``kinds`` name the behaviours the root
    takes part in; ``attributes``, ``inner`` (trusted markup placed after the picture),
    ``css`` and ``scripts`` extend the fragment. Attribute values are escaped here.
    """
    tip, ink = _colors(scene)
    if svg is None:
        svg = render_svg(scene, responsive=True, metadata=True)
    # Filter ids are the only ids in the picture; make them this diagram's own.
    mark = hashlib.blake2b(svg.encode(), digest_size=4).hexdigest()
    svg = svg.replace('"intarsia-shadow-', f'"intarsia-{mark}-shadow-').replace(
        '"url(#intarsia-shadow-', f'"url(#intarsia-{mark}-shadow-'
    )
    extra = "".join(f' {name}="{html.escape(value, quote=True)}"' for name, value in attributes)
    code = "".join(f"<script>{script}</script>\n" for script in (_SCRIPT, *scripts))
    return (
        f'<div class="intarsia-diagram" data-intarsia-root="{" ".join(kinds)}"{extra} '
        f'style="--ia-tip-bg:{tip};--ia-tip-fg:{ink};--ia-accent:#257de0">\n'
        f"<style>{_CSS}{css}</style>\n{svg}"
        f'<div class="ia-tip" role="status" hidden></div>\n{inner}</div>\n{code}'
    )


def render_html(scene: Scene, *, full: bool = True, title: str | None = None) -> str:
    """Render a scene as interactive HTML: a fragment, or a complete page with ``full``."""
    body = fragment(scene)
    if not full:
        return body
    background = scene.background if isinstance(scene.background, str) else "#ffffff"
    return page(body, title=title or scene.title or "Diagram", background=background)


class InteractiveDiagram:
    """A diagram that shows itself as interactive HTML in a notebook.

    Returned by ``Diagram.interactive()``. Where the notebook does not run scripts the
    static picture is shown.
    """

    __slots__ = ("_scene",)

    def __init__(self, scene: Scene, /) -> None:
        self._scene = scene

    def __repr__(self) -> str:
        return f"InteractiveDiagram({self._scene.width:g} x {self._scene.height:g})"

    def to_html(self, *, full: bool = True, title: str | None = None) -> str:
        """The interactive diagram as one self-contained HTML string."""
        return render_html(self._scene, full=full, title=title)

    def _repr_html_(self) -> str:
        return render_html(self._scene, full=False)

    def _repr_svg_(self) -> str:
        # For front ends that cannot show HTML output: the static picture.
        return render_svg(self._scene, responsive=True)
