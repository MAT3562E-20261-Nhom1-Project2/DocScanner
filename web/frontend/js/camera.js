// Camera của trình duyệt (getUserMedia). Chỉ chạy trong ngữ cảnh an toàn: localhost hoặc HTTPS.

import { MAX_SIDE, grabFrame, normalizeImage, toBlob } from "./image.js";

export const cameraSupported = () => !!(window.isSecureContext && navigator.mediaDevices?.getUserMedia);

const timeout = (promise, ms) => Promise.race([
  promise,
  new Promise((_, reject) => setTimeout(() => reject(new Error("timeout")), ms)),
]);

export class Camera {
  constructor(video) {
    this.video = video;
    this.stream = null;
    this.track = null;
    this.torchOn = false;
  }

  async start(deviceId = null) {
    this.stop();
    // Xin độ phân giải cao nhất có thể; trình duyệt tự hạ xuống mức camera hỗ trợ.
    const video = { width: { ideal: 3840 }, height: { ideal: 2160 } };
    if (deviceId) video.deviceId = { exact: deviceId };
    else video.facingMode = { ideal: "environment" };
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ video, audio: false });
    } catch (e) {
      if (e.name !== "OverconstrainedError" && e.name !== "ConstraintNotSatisfiedError") throw e;
      stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
    }
    this.stream = stream;
    this.track = stream.getVideoTracks()[0];
    this.torchOn = false;
    this.video.srcObject = stream;
    if (!this.video.videoWidth) {
      await new Promise((resolve) => this.video.addEventListener("loadedmetadata", resolve, { once: true }));
    }
    await this.video.play().catch(() => {});
  }

  stop() {
    this.stream?.getTracks().forEach((t) => t.stop());
    this.stream = null;
    this.track = null;
    this.torchOn = false;
    this.video.srcObject = null;
  }

  get active() { return !!this.stream && this.video.videoWidth > 0; }

  get deviceId() { return this.track?.getSettings?.().deviceId ?? null; }

  canTorch() {
    try { return !!this.track?.getCapabilities?.().torch; } catch { return false; }
  }

  async setTorch(on) {
    await this.track.applyConstraints({ advanced: [{ torch: on }] });
    this.torchOn = on;
  }

  static async list() {
    try {
      return (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
    } catch {
      return [];
    }
  }

  /** Ảnh nhỏ của khung hình hiện tại, để dò khung giấy trực tiếp. */
  async preview(maxSide = 640) {
    const c = grabFrame(this.video, maxSide);
    return { blob: await toBlob(c, "image/jpeg", 0.75), width: c.width, height: c.height };
  }

  /**
   * Chụp một ảnh. Luồng video độ phân giải thấp (dưới khoảng 3.5 MP) thì thử ImageCapture
   * để lấy ảnh tĩnh đủ độ phân giải của cảm biến; không được thì lấy khung hình video.
   */
  async capture() {
    const v = this.video;
    if (v.videoWidth * v.videoHeight < 3.5e6 && "ImageCapture" in window && this.track) {
      try {
        const ic = new window.ImageCapture(this.track);
        const settings = {};
        const caps = await timeout(ic.getPhotoCapabilities(), 1500).catch(() => null);
        if (caps?.fillLightMode?.includes("off")) settings.fillLightMode = "off";
        const blob = await timeout(ic.takePhoto(settings), 4000);
        return await normalizeImage(blob);
      } catch {
        // dùng khung hình video bên dưới
      }
    }
    const c = grabFrame(v, MAX_SIDE);
    return { blob: await toBlob(c, "image/jpeg", 0.92), width: c.width, height: c.height };
  }
}
