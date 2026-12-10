function [torque, design, estimate, magneticTorque, sensorTrace] = controller( ...
    t, state, qDesired, wheelSpeeds, failedWheels, J, dt, previousMagneticTorque)
% Input state is simulation truth.


persistent xHat attitudeReference P lastTime lastWheelSpeeds lqr lastJ lastDt
if nargin < 8
    previousMagneticTorque = zeros(3,1);
end

wheelAxes = [1 1 -1 -1; 1 -1 1 -1; 1 -1 -1 1] / sqrt(3);
rotorInertia = 0.5 * 0.13 * 0.02^2;

%% LQR design
if isempty(lqr) || ~isequal(J, lastJ) || dt ~= lastDt
    lqr = attitudeLqr(J, dt);
end

%% Simulated Sun sensor, magnetometer, and rate gyro

sunReference = [1; 0; 0];
magneticReference = [1; 0; 2] / sqrt(5);
sigmaSun = 0.005;
sigmaMagnetic = 0.01;
sigmaGyro = deg2rad(0.1);
sunTrue = bodyVector(state(1:4), sunReference);
magneticTrue = bodyVector(state(1:4), magneticReference);
sunMeasured = sunTrue + sigmaSun * randn(3,1);
magneticMeasured = magneticTrue + sigmaMagnetic * randn(3,1);
omegaMeasured = state(5:7) + sigmaGyro * randn(3,1);

%% Linear Kalman filter on TRIAD attitude and gyro measurements
inertialBasis = vectorBasis(sunReference, magneticReference);
bodyBasis = vectorBasis(sunMeasured, magneticMeasured);
qMeasured = rotationMatrixQuat(inertialBasis * bodyBasis.');
% Approximate TRIAD rotation-vector noise by a fixed per-axis variance.
sigmaAttitude = deg2rad(0.5);
Rk = diag([sigmaAttitude^2 * ones(1,3), sigmaGyro^2 * ones(1,3)]);
% Allow for the attitude linearization and nominal wheel torque model.
sigmaProcess = deg2rad([2.0 * ones(1,3), 1.0 * ones(1,3)]);
Qk = dt * diag(sigmaProcess.^2);

if isempty(lastTime) || t <= lastTime || ~isequal(J, lastJ)
    attitudeReference = qDesired;
    xHat = [rotationError(attitudeReference, qMeasured); omegaMeasured];
    P = Rk;
else
    elapsed = t - lastTime;
    appliedTorque = previousMagneticTorque + wheelAxes * ...
        (rotorInertia / elapsed * (wheelSpeeds - lastWheelSpeeds));

    xPredicted = lqr.A * xHat + lqr.B * appliedTorque;
    PPredicted = lqr.A * P * lqr.A.' + Qk;


    measurement = [rotationError(attitudeReference, qMeasured); omegaMeasured];
    gain = PPredicted / (PPredicted + Rk);
    xHat = xPredicted + gain * (measurement - xPredicted);
    residual = eye(6) - gain;
    P = residual * PPredicted * residual.' + gain * Rk * gain.';
    P = (P + P.') / 2;
end

%% State feedback using the estimated attitude and body rate
qHat = quatProduct(attitudeReference, rotationQuat(xHat(1:3)));
omegaHat = xHat(4:6);
trackingError = [rotationError(qDesired, qHat); omegaHat];
torque = -lqr.K * trackingError;
design = lqr;
estimate = [qHat; omegaHat];

%% Magnetic momentum unloading
% Positive external torque lets the wheels apply negative body torque
% and reduce their simulated momentum while preserving pointing.
availableSpeeds = wheelSpeeds;
availableSpeeds(failedWheels) = 0;
wheelMomentum = rotorInertia * wheelAxes * availableSpeeds;
fieldStrength = 40e-6;
dipoleLimit = 0.2;
unloadGain = 0.02;
estimatedField = fieldStrength * bodyVector(qHat, magneticReference);
dipole = cross(estimatedField, unloadGain * wheelMomentum) ...
    / dot(estimatedField, estimatedField);
if norm(dipole) > dipoleLimit
    dipole = dipoleLimit * dipole / norm(dipole);
end
magneticTorque = cross(dipole, fieldStrength * magneticTrue);

%% Sensor diagnostics for the benchmark
sensorTrace = [[sunTrue; magneticTrue; state(5:7)], ...
    [sunMeasured; magneticMeasured; omegaMeasured], ...
    [bodyVector(qHat, sunReference); bodyVector(qHat, magneticReference); omegaHat]];

lastTime = t;
lastWheelSpeeds = wheelSpeeds;
lastJ = J;
lastDt = dt;
end

function vector = bodyVector(q, reference)
rotated = quatProduct(quatProduct([q(1); -q(2:4)], [0; reference]), q);
vector = rotated(2:4);
end

function basis = vectorBasis(first, second)
first = first / norm(first);
normal = cross(first, second);
normal = normal / norm(normal);
basis = [first, normal, cross(first, normal)];
end

function q = rotationMatrixQuat(C)
v = [C(3,2)-C(2,3); C(1,3)-C(3,1); C(2,1)-C(1,2)];
traceC = trace(C);
M = [traceC, v.'; v, C + C.' - traceC * eye(3)];
[vectors, values] = eig(M, 'vector');
[~, largest] = max(values);
q = vectors(:, largest);
end

function design = attitudeLqr(J, dt)
inverseInertia = J \ eye(3);
A = [eye(3), dt * eye(3); zeros(3), eye(3)];
B = [dt^2/2 * inverseInertia; dt * inverseInertia];

openLoopPoles = eig(A);


attitudeWeight = 32;
rateWeight = 3;
effortWeight = 0.35;
Q = blkdiag(attitudeWeight * eye(3), rateWeight * eye(3));
R = effortWeight * (inverseInertia.' * inverseInertia);

K = solveLqrGain(A, B, Q, R);

closedLoopPoles = eig(A - B * K);
design = struct('A', A, 'B', B, 'Q', Q, 'R', R, 'K', K, ...
    'openLoopPoles', openLoopPoles, 'closedLoopPoles', closedLoopPoles);
end

function K = solveLqrGain(A, B, Q, R)
P = Q;
for iteration = 1:10000
    K = (R + B.' * P * B) \ (B.' * P * A);
    closedLoop = A - B * K;
    nextP = Q + K.' * R * K + closedLoop.' * P * closedLoop;
    if norm(nextP - P, 'fro') <= 1e-10 * norm(nextP, 'fro')
        return
    end
    P = nextP;
end
error('controller:LqrConvergence', 'The discrete LQR Riccati iteration did not converge.');
end

function rotation = rotationError(reference, attitude)
relative = quatProduct([reference(1); -reference(2:4)], attitude);
if relative(1) < 0
    relative = -relative;
end
vector = relative(2:4);
sineHalfAngle = norm(vector);
if sineHalfAngle < 1e-12
    rotation = 2 * vector;
else
    rotation = (2 * atan2(sineHalfAngle, relative(1)) / sineHalfAngle) * vector;
end
end

function q = rotationQuat(rotation)
angle = norm(rotation);
if angle < 1e-12
    q = [1; rotation/2];
else
    q = [cos(angle/2); (sin(angle/2) / angle) * rotation];
end
end

function q = quatProduct(a, b)
u = a(2:4);
v = b(2:4);
q = [a(1)*b(1) - u.'*v; a(1)*v + b(1)*u + cross(u,v)];
end
