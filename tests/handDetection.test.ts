import { describe, expect, it } from 'vitest';
import { measureHandLandmarks, resolveHandedness, type HandLandmarkLike } from '../modules/handDetection';

function makeHand(): HandLandmarkLike[] {
  return Array.from({ length: 21 }, () => ({ x: 0.5, y: 0.5, z: 0 }));
}

describe('markerless hand pose', () => {
  it('maps the palm center and wrist-to-knuckle direction to a baton pose', () => {
    const landmarks = makeHand();
    landmarks[0] = { x: 0.5, y: 0.7, z: 0 };
    landmarks[5] = { x: 0.4, y: 0.5, z: -0.04 };
    landmarks[9] = { x: 0.5, y: 0.45, z: -0.06 };
    landmarks[13] = { x: 0.55, y: 0.5, z: -0.04 };
    landmarks[17] = { x: 0.6, y: 0.5, z: -0.03 };

    const measurement = measureHandLandmarks(landmarks, 1234, 0.9);

    expect(measurement).not.toBeNull();
    expect(measurement?.pose.timestamp).toBe(1234);
    expect(measurement?.pose.confidence).toBe(0.9);
    expect(measurement?.direction.x).toBeCloseTo(0);
    expect(measurement?.direction.y).toBeCloseTo(-1);
    expect(measurement?.pose.rotation.z).toBeCloseTo(0);
    expect(measurement?.pose.position.z).toBeGreaterThan(0.5);
  });

  it('rejects incomplete landmark sets', () => {
    expect(measureHandLandmarks(makeHand().slice(0, 10))).toBeNull();
  });

  it('uses palm size as a monotonic relative depth signal', () => {
    const farHand = makeHand();
    farHand[0] = { x: 0.5, y: 0.65, z: 0 };
    farHand[5] = { x: 0.46, y: 0.5, z: 0 };
    farHand[9] = { x: 0.5, y: 0.44, z: 0 };
    farHand[17] = { x: 0.54, y: 0.5, z: 0 };

    const nearHand = farHand.map((landmark) => ({ ...landmark }));
    nearHand[5] = { x: 0.36, y: 0.5, z: 0 };
    nearHand[17] = { x: 0.64, y: 0.5, z: 0 };

    const far = measureHandLandmarks(farHand);
    const near = measureHandLandmarks(nearHand);

    expect(far).not.toBeNull();
    expect(near).not.toBeNull();
    expect(near!.pose.position.z).toBeGreaterThan(far!.pose.position.z);
    expect(near!.pose.position.z).toBeLessThanOrEqual(1);
    expect(far!.pose.position.z).toBeGreaterThanOrEqual(0);
  });

  it('keeps palmSpan and Z depth invariant under 90-degree rotation on 16:9 video', () => {
    const aspect = 16 / 9;
    const horizontal = makeHand();
    horizontal[0] = { x: 0.5, y: 0.7, z: 0 };
    horizontal[5] = { x: 0.4, y: 0.5, z: 0 };
    horizontal[9] = { x: 0.5, y: 0.45, z: 0 };
    horizontal[17] = { x: 0.6, y: 0.5, z: 0 }; // 0.20 of image width

    const vertical = makeHand();
    vertical[0] = { x: 0.3, y: 0.5, z: 0 };
    // Same physical length (0.20 * W) along Y axis is 0.20 * aspect in normalized Y!
    vertical[5] = { x: 0.5, y: 0.5 - 0.1 * aspect, z: 0 };
    vertical[9] = { x: 0.55, y: 0.5, z: 0 };
    vertical[17] = { x: 0.5, y: 0.5 + 0.1 * aspect, z: 0 };

    const hMeas = measureHandLandmarks(horizontal, 0, 1, { aspectRatio: aspect });
    const vMeas = measureHandLandmarks(vertical, 0, 1, { aspectRatio: aspect });

    expect(hMeas!.palmSpan).toBeCloseTo(vMeas!.palmSpan, 5);
    expect(hMeas!.pose.position.z).toBeCloseTo(vMeas!.pose.position.z, 5);
  });

  it('mirrors X position and handedness consistently in selfie mirror mode', () => {
    const hand = makeHand().map(() => ({ x: 0.25, y: 0.5, z: 0 }));
    hand[0] = { x: 0.25, y: 0.7, z: 0 };
    hand[5] = { x: 0.18, y: 0.5, z: 0 };
    hand[9] = { x: 0.25, y: 0.42, z: 0 };
    hand[13] = { x: 0.29, y: 0.5, z: 0 };
    hand[17] = { x: 0.32, y: 0.5, z: 0 };

    const raw = measureHandLandmarks(hand, 0, 1, { mirror: false });
    const mirrored = measureHandLandmarks(hand, 0, 1, { mirror: true });

    expect(raw!.pose.position.x).toBeLessThan(0);
    expect(mirrored!.pose.position.x).toBeCloseTo(-raw!.pose.position.x, 5);
    expect(resolveHandedness('Left', true)).toBe('Right');
    expect(resolveHandedness('Right', true)).toBe('Left');
    expect(resolveHandedness('Left', false)).toBe('Left');
  });

  it('computes non-zero yaw when the palm turns around the vertical axis', () => {
    const turned = makeHand();
    turned[0] = { x: 0.5, y: 0.7, z: 0 };
    turned[5] = { x: 0.44, y: 0.5, z: -0.08 };
    turned[9] = { x: 0.5, y: 0.45, z: 0 };
    turned[17] = { x: 0.56, y: 0.5, z: 0.08 };

    const meas = measureHandLandmarks(turned, 0, 1);
    expect(Math.abs(meas!.pose.rotation.y)).toBeGreaterThan(0.5);
  });
});
