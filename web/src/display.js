// Catmull-Rom interpolation using nine bilinear taps, followed by a
// contrast-adaptive five-tap sharpening pass based on FidelityFX CAS.
const vertex = `#version 300 es
out vec2 uv;
void main(){
  vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  gl_Position = vec4(p*2.-1.,0.,1.);
  uv = vec2(p.x,1.-p.y);
}`;
const fragment = `#version 300 es
precision highp float;
uniform sampler2D frame;
uniform bool hd;
in vec2 uv;
out vec4 color;
vec3 cubic(vec2 p, vec2 d){
  vec2 coord = p/d - .5;
  vec2 f = fract(coord);
  vec2 a = f*(-.5+f*(1.-.5*f));
  vec2 b = 1.+f*f*(-2.5+1.5*f);
  vec2 c = f*(.5+f*(2.-1.5*f));
  vec2 e = .5*f*f*(f-1.);
  vec2 mid = b+c;
  vec2 base = (floor(coord)+.5)*d;
  vec2 l=base-d, m=base+d*c/mid, r=base+2.*d;
  return
    a.y*(a.x*texture(frame,l).rgb+mid.x*texture(frame,vec2(m.x,l.y)).rgb+e.x*texture(frame,vec2(r.x,l.y)).rgb)
   +mid.y*(a.x*texture(frame,vec2(l.x,m.y)).rgb+mid.x*texture(frame,m).rgb+e.x*texture(frame,vec2(r.x,m.y)).rgb)
   +e.y*(a.x*texture(frame,vec2(l.x,r.y)).rgb+mid.x*texture(frame,vec2(m.x,r.y)).rgb+e.x*texture(frame,r).rgb);
}
void main(){
  if(!hd){color=texture(frame,uv); return;}
  vec2 d=1./vec2(textureSize(frame,0));
  vec3 center=clamp(cubic(uv,d),0.,1.);
  vec3 n=texture(frame,uv-d.y*vec2(0,1)).rgb, s=texture(frame,uv+d.y*vec2(0,1)).rgb;
  vec3 w=texture(frame,uv-d.x*vec2(1,0)).rgb, e=texture(frame,uv+d.x*vec2(1,0)).rgb;
  vec3 lo=min(center,min(min(n,s),min(w,e)));
  vec3 hi=max(center,max(max(n,s),max(w,e)));
  vec3 weight=-.15*sqrt(clamp(min(lo,1.-hi)/max(hi,vec3(.0001)),0.,1.));
  color=vec4((center+weight*(n+s+w+e))/(1.+4.*weight),1.);
}`;

export {PRESENT_CATMULL_CAS_WGSL, WGSL_PRESENT_SHADERS, WebGpuPresenter} from './webgpu_present.js';

export function display(canvas) {
  const gl = canvas.getContext('webgl2', {alpha:false, antialias:false, preserveDrawingBuffer:false});
  if (!gl) {
    const ctx = canvas.getContext('2d');
    return {hd:false, draw(data, w, h) {
      if (canvas.width !== w || canvas.height !== h) { canvas.width=w; canvas.height=h; }
      ctx.putImageData(new ImageData(data,w,h),0,0);
    }, redraw() {}};
  }
  const program = gl.createProgram();
  for (const [type, source] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader));
    gl.attachShader(program, shader);
  }
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program));
  gl.useProgram(program);
  const hd = gl.getUniformLocation(program, 'hd');
  gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  let textureWidth = 0, textureHeight = 0, lastEnhance = false;
  function present(w, h, enhance) {
    const scale = enhance ? 2 : 1;
    if (canvas.width !== w*scale || canvas.height !== h*scale) {
      canvas.width = w*scale;
      canvas.height = h*scale;
      gl.viewport(0,0,canvas.width,canvas.height);
    }
    gl.uniform1i(hd, +enhance);
    gl.drawArrays(gl.TRIANGLES,0,3);
    lastEnhance = !!enhance;
  }
  return {hd:true, draw(data, w, h, enhance) {
    if (textureWidth !== w || textureHeight !== h) {
      gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,w,h,0,gl.RGBA,gl.UNSIGNED_BYTE,data);
      textureWidth = w;
      textureHeight = h;
    } else {
      gl.texSubImage2D(gl.TEXTURE_2D,0,0,0,w,h,gl.RGBA,gl.UNSIGNED_BYTE,data);
    }
    present(w, h, enhance);
  }, redraw(enhance = lastEnhance) {
    if (textureWidth > 0 && textureHeight > 0) present(textureWidth, textureHeight, enhance);
  }};
}
