// Shared, deliberately restrained turn selection for both Hugo web views.
export class FaceTurnController {
  constructor() {
    this.direction = 'front';
    this.yaw = null;
    this.lastSeenAt = Number.NEGATIVE_INFINITY;
  }

  update(face, now) {
    const measured = Number(face?.yaw);
    if (!face || !Number.isFinite(measured) || Math.abs(measured) > 75) {
      return this.current(now);
    }
    this.lastSeenAt = now;
    this.yaw = this.yaw === null ? measured : this.yaw * .7 + measured * .3;
    if (this.yaw >= 12) this.direction = 'right';
    else if (this.yaw <= -12) this.direction = 'left';
    else if (Math.abs(this.yaw) <= 7) this.direction = 'front';
    return this.direction;
  }

  current(now) {
    if (now - this.lastSeenAt > 600) {
      this.direction = 'front';
      this.yaw = null;
    }
    return this.direction;
  }
}
