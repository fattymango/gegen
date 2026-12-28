/** A straight (pinhole) view into a panorama video, drawn with WebGL: the panorama's columns are angles around the
 * mast and its rows angles below the horizon (gegen.rig.Pano), so lines that are straight on the pitch come out
 * straight, like a real camera turning on the mast. */
export type PanoAngles = { across: number; down: number; top: number }

const VERT = `attribute vec2 p; varying vec2 s; void main() { s = p; gl_Position = vec4(p, 0.0, 1.0); }`
const FRAG = `precision highp float;
varying vec2 s;
uniform sampler2D tex;
uniform vec2 half_;     // tan of half the view's width and height
uniform vec3 look;      // azimuth (share of the width), angle below the horizon (radians), unused
uniform vec3 pano;      // radians across, radians down, angle of the top row
void main() {
  vec3 r = vec3(s.x * half_.x, -s.y * half_.y, 1.0);                     // x right, y down, z forward
  float c = cos(look.y), n = sin(look.y);
  vec3 d = vec3(r.x, r.y * c + r.z * n, -r.y * n + r.z * c);            // tilted down by look.y
  float az = look.x * pano.x + atan(d.x, d.z);
  float el = atan(d.y, length(d.xz));
  vec2 uv = vec2(az / pano.x, (el - pano.z) / pano.y);
  if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) { gl_FragColor = vec4(0.0, 0.0, 0.0, 1.0); return; }
  gl_FragColor = texture2D(tex, uv);
}`

export function straightView(canvas: HTMLCanvasElement, video: HTMLVideoElement, pano: PanoAngles) {
  const gl = canvas.getContext('webgl', { alpha: false })
  if (!gl) return null
  const shader = (type: number, src: string) => {
    const sh = gl.createShader(type)!
    gl.shaderSource(sh, src); gl.compileShader(sh)
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh) ?? 'shader')
    return sh
  }
  const prog = gl.createProgram()!
  gl.attachShader(prog, shader(gl.VERTEX_SHADER, VERT)); gl.attachShader(prog, shader(gl.FRAGMENT_SHADER, FRAG))
  gl.linkProgram(prog); gl.useProgram(prog)
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer())
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW)
  const at = gl.getAttribLocation(prog, 'p')
  gl.enableVertexAttribArray(at); gl.vertexAttribPointer(at, 2, gl.FLOAT, false, 0, 0)
  gl.bindTexture(gl.TEXTURE_2D, gl.createTexture())
  for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]])
    gl.texParameteri(gl.TEXTURE_2D, k, v)
  const u = (name: string) => gl.getUniformLocation(prog, name)
  gl.uniform3f(u('pano'), pano.across, pano.down, pano.top)
  /** Draw the view centred on (cx, cy), shares of the panorama's width and height, showing `vfov` radians top to bottom. */
  return (cx: number, cy: number, vfov: number) => {
    const w = Math.round(canvas.clientWidth * devicePixelRatio), h = Math.round(canvas.clientHeight * devicePixelRatio)
    if (!w || !h || video.readyState < 2) return
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h }
    gl.viewport(0, 0, w, h)
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, video)
    const ty = Math.tan(vfov / 2)
    gl.uniform2f(u('half_'), ty * w / h, ty)
    gl.uniform3f(u('look'), cx, pano.top + cy * pano.down, 0)
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4)
  }
}
