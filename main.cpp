#include "raylib.h"
#include "raymath.h"
#include "rlgl.h"
#include <vector>
#include <cmath>
#include <cstdlib>

// ---------------------------------------------------------------- tank size
static const float TW = 6.0f;       // width  (x)
static const float TH = 4.0f;       // height (y)
static const float TD = 3.5f;       // depth  (z)
static const float GLASS = 0.05f;   // glass thickness
static const float FLOOR_Y = 0.35f; // top of the sand
static const float WATER_Y = 3.6f;  // water surface

static float RF(float a, float b) { return a + (b - a) * (std::rand() / (float)RAND_MAX); }

// ---------------------------------------------------------- static obstacles
struct Rock { Vector3 c; float r; };
static const Rock ROCKS[] = {
    {{-2.3f, FLOOR_Y, 1.0f}, 0.32f},
    {{1.6f, FLOOR_Y, -1.1f}, 0.26f},
    {{-0.3f, FLOOR_Y, 1.35f}, 0.20f},
};

// ------------------------------------------------------------------ ragdoll
enum Part {
    HEAD, NECK, L_SHO, R_SHO, L_ELB, R_ELB, L_HAND, R_HAND,
    PELVIS, L_HIP, R_HIP, L_KNEE, R_KNEE, L_FOOT, R_FOOT, NP
};

// Rest pose (pelvis at origin, ~1.7 units tall, facing -z)
static const Vector3 POSE[NP] = {
    {0.00f, 0.72f, 0}, {0.00f, 0.55f, 0},
    {-0.20f, 0.50f, 0}, {0.20f, 0.50f, 0},
    {-0.22f, 0.22f, 0}, {0.22f, 0.22f, 0},
    {-0.24f, -0.05f, 0}, {0.24f, -0.05f, 0},
    {0.00f, 0.00f, 0},
    {-0.12f, -0.05f, 0}, {0.12f, -0.05f, 0},
    {-0.12f, -0.47f, 0}, {0.12f, -0.47f, 0},
    {-0.12f, -0.89f, 0}, {0.12f, -0.89f, 0},
};
static const float RADIUS[NP]  = {0.13f, 0.05f, 0.07f, 0.07f, 0.055f, 0.055f, 0.05f, 0.05f,
                                  0.10f, 0.08f, 0.08f, 0.07f, 0.07f, 0.07f, 0.07f};
static const float INVMASS[NP] = {0.25f, 1.0f, 0.7f, 0.7f, 1.2f, 1.2f, 2.0f, 2.0f,
                                  0.25f, 0.5f, 0.5f, 0.9f, 0.9f, 1.2f, 1.2f};
// relative "sinkiness": head floats up, feet/pelvis sink -> drifts roughly upright
static const float SINK[NP]    = {0.5f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.8f, 0.8f,
                                  1.3f, 1.2f, 1.2f, 1.1f, 1.1f, 1.4f, 1.4f};

struct Particle   { Vector3 pos, prev; float invMass, radius; };
struct Constraint { int a, b; float minLen, maxLen; };

struct Ragdoll {
    Particle p[NP];
    std::vector<Constraint> con;
    int grabbed = -1;
    float grabDist = 0;
    Vector3 grabTarget{0, 0, 0};

    Ragdoll() { Build(); Reset(); }

    void Build() {
        auto D = [&](int a, int b) { return Vector3Distance(POSE[a], POSE[b]); };
        auto rigid = [&](int a, int b) { float d = D(a, b); con.push_back({a, b, d, d}); };
        auto limit = [&](int a, int b, float lo, float hi) { float d = D(a, b); con.push_back({a, b, d * lo, d * hi}); };
        auto apart = [&](int a, int b, float minLen) { con.push_back({a, b, minLen, 1000.0f}); };

        // Torso: two rigid triangles (neck+shoulders, pelvis+hips) braced against each other
        int top[3] = {NECK, L_SHO, R_SHO};
        int bot[3] = {PELVIS, L_HIP, R_HIP};
        for (int i = 0; i < 3; i++)
            for (int j = i + 1; j < 3; j++) { rigid(top[i], top[j]); rigid(bot[i], bot[j]); }
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) rigid(top[i], bot[j]);

        // Head: rigid neck, limited tilt
        rigid(HEAD, NECK);
        limit(HEAD, PELVIS, 0.82f, 1.0f);
        limit(HEAD, L_SHO, 0.70f, 1.15f);
        limit(HEAD, R_SHO, 0.70f, 1.15f);

        for (int s = 0; s < 2; s++) {
            int sho = L_SHO + s, elb = L_ELB + s, hand = L_HAND + s;
            int hip = L_HIP + s, knee = L_KNEE + s, foot = L_FOOT + s;
            // arm
            rigid(sho, elb);
            rigid(elb, hand);
            limit(sho, hand, 0.15f, 1.0f);   // elbow can't fold flat
            // leg
            rigid(hip, knee);
            rigid(knee, foot);
            limit(hip, foot, 0.30f, 1.0f);   // knee can't fold flat
            limit(knee, NECK, 0.60f, 1.5f);  // thigh can't swing up into the chest
        }
        apart(L_HAND, R_HAND, 0.10f);
        apart(L_KNEE, R_KNEE, 0.14f);
        apart(L_FOOT, R_FOOT, 0.16f);
    }

    void Reset() {
        Vector3 axis = Vector3Normalize({RF(-1, 1), RF(-1, 1), RF(-1, 1)});
        float ang = RF(0.8f, 2.4f);
        Vector3 c = {0, 2.2f, 0};
        for (int i = 0; i < NP; i++) {
            p[i].pos = Vector3Add(c, Vector3RotateByAxisAngle(POSE[i], axis, ang));
            p[i].prev = p[i].pos;
            p[i].invMass = INVMASS[i];
            p[i].radius = RADIUS[i];
        }
        grabbed = -1;
    }

    void Flail() {
        int limbs[] = {L_HAND, R_HAND, L_FOOT, R_FOOT, L_ELB, R_ELB, L_KNEE, R_KNEE};
        for (int i : limbs) {
            Vector3 imp = {RF(-1, 1) * 0.02f, RF(-1, 1) * 0.02f, RF(-1, 1) * 0.02f};
            p[i].prev = Vector3Subtract(p[i].prev, imp);   // adds velocity
        }
    }

    // keep a particle inside the water volume, and out of the rocks
    void Collide(Particle &q) {
        float r = q.radius;
        float lx = -TW / 2 + GLASS + r, hx = TW / 2 - GLASS - r;
        float lz = -TD / 2 + GLASS + r, hz = TD / 2 - GLASS - r;
        float ly = FLOOR_Y + r, hy = WATER_Y - r;
        if (q.pos.x < lx) { q.pos.x = lx; q.prev.x = lx; }
        if (q.pos.x > hx) { q.pos.x = hx; q.prev.x = hx; }
        if (q.pos.z < lz) { q.pos.z = lz; q.prev.z = lz; }
        if (q.pos.z > hz) { q.pos.z = hz; q.prev.z = hz; }
        if (q.pos.y < ly) { q.pos.y = ly; q.prev.y = ly; }
        if (q.pos.y > hy) { q.pos.y = hy; q.prev.y = hy; }
        for (const Rock &rk : ROCKS) {
            Vector3 d = Vector3Subtract(q.pos, rk.c);
            float len = Vector3Length(d), minD = rk.r + r;
            if (len < minD && len > 1e-6f)
                q.pos = Vector3Add(rk.c, Vector3Scale(d, minD / len));
        }
    }

    void Step(float dt, float t) {
        // Verlet integration with water drag + gentle current
        for (int i = 0; i < NP; i++) {
            Particle &q = p[i];
            Vector3 v = Vector3Scale(Vector3Subtract(q.pos, q.prev), 0.992f);
            float l = Vector3Length(v);
            if (l > 0.06f) v = Vector3Scale(v, 0.06f / l);
            Vector3 a = {0.3f * sinf(t * 0.6f + i * 1.7f), -0.9f * SINK[i], 0.3f * cosf(t * 0.5f + i * 2.3f)};
            q.prev = q.pos;
            q.pos = Vector3Add(Vector3Add(q.pos, v), Vector3Scale(a, dt * dt));
        }

        // Held by the mouse: move towards the target and act as an immovable anchor
        float savedInv = 0;
        if (grabbed >= 0) {
            Particle &g = p[grabbed];
            Vector3 d = Vector3Subtract(grabTarget, g.pos);
            float l = Vector3Length(d);
            if (l > 0.08f) d = Vector3Scale(d, 0.08f / l);
            g.pos = Vector3Add(g.pos, d);
            savedInv = g.invMass;
            g.invMass = 0;
        }

        for (int it = 0; it < 10; it++) {
            for (const Constraint &k : con) {
                Particle &A = p[k.a], &B = p[k.b];
                Vector3 d = Vector3Subtract(B.pos, A.pos);
                float len = Vector3Length(d);
                if (len < 1e-6f) continue;
                float target = Clamp(len, k.minLen, k.maxLen);
                float w = A.invMass + B.invMass;
                if (w <= 0 || fabsf(len - target) < 1e-7f) continue;
                Vector3 corr = Vector3Scale(d, (len - target) / len / w);
                A.pos = Vector3Add(A.pos, Vector3Scale(corr, A.invMass));
                B.pos = Vector3Subtract(B.pos, Vector3Scale(corr, B.invMass));
            }
            for (int i = 0; i < NP; i++) Collide(p[i]);
        }

        if (grabbed >= 0) p[grabbed].invMass = savedInv;

        // sand friction
        for (int i = 0; i < NP; i++) {
            Particle &q = p[i];
            if (q.pos.y <= FLOOR_Y + q.radius + 0.002f) {
                q.prev.x += (q.pos.x - q.prev.x) * 0.25f;
                q.prev.z += (q.pos.z - q.prev.z) * 0.25f;
            }
        }
    }

    void Draw() const {
        const Color skin = {240, 190, 150, 255}, shirt = {50, 110, 200, 255};
        const Color pants = {60, 60, 90, 255}, shoe = {90, 60, 40, 255}, hair = {70, 45, 25, 255};
        auto bone = [&](int a, int b, float r, Color c) {
            DrawCylinderEx(p[a].pos, p[b].pos, r, r, 10, c);
        };
        auto ball = [&](int a, float r, Color c) { DrawSphereEx(p[a].pos, r, 10, 10, c); };

        Vector3 sc = Vector3Scale(Vector3Add(p[L_SHO].pos, p[R_SHO].pos), 0.5f);
        Vector3 hc = Vector3Scale(Vector3Add(p[L_HIP].pos, p[R_HIP].pos), 0.5f);

        // torso + pelvis
        DrawCylinderEx(sc, hc, 0.19f, 0.16f, 14, shirt);
        DrawSphereEx(sc, 0.19f, 12, 12, shirt);
        DrawSphereEx(hc, 0.16f, 12, 12, pants);

        // head, hair, face
        Vector3 up = Vector3Normalize(Vector3Subtract(p[NECK].pos, p[PELVIS].pos));
        Vector3 right = Vector3Normalize(Vector3Subtract(p[R_SHO].pos, p[L_SHO].pos));
        Vector3 fwd = Vector3Normalize(Vector3CrossProduct(up, right));
        bone(NECK, HEAD, 0.05f, skin);
        ball(HEAD, 0.13f, skin);
        DrawSphereEx(Vector3Add(p[HEAD].pos, Vector3Add(Vector3Scale(up, 0.045f), Vector3Scale(fwd, -0.035f))),
                     0.125f, 10, 10, hair);
        for (int s = -1; s <= 1; s += 2) {
            Vector3 e = Vector3Add(p[HEAD].pos, Vector3Add(Vector3Scale(fwd, 0.115f),
                        Vector3Add(Vector3Scale(up, 0.01f), Vector3Scale(right, 0.045f * s))));
            DrawSphereEx(e, 0.018f, 6, 6, BLACK);
        }

        for (int s = 0; s < 2; s++) {
            int sho = L_SHO + s, elb = L_ELB + s, hand = L_HAND + s;
            int hip = L_HIP + s, knee = L_KNEE + s, foot = L_FOOT + s;
            ball(sho, 0.08f, shirt);
            bone(sho, elb, 0.055f, shirt);
            ball(elb, 0.055f, skin);
            bone(elb, hand, 0.045f, skin);
            ball(hand, 0.055f, skin);
            bone(hip, knee, 0.085f, pants);
            ball(knee, 0.08f, pants);
            bone(knee, foot, 0.06f, pants);
            DrawSphereEx(Vector3Add(p[foot].pos, Vector3Scale(fwd, 0.05f)), 0.075f, 8, 8, shoe);
        }

        if (grabbed >= 0) DrawSphereWires(p[grabbed].pos, 0.16f, 8, 8, YELLOW);
    }
};

// --------------------------------------------------------------------- fish
struct Fish { Vector3 pos; float yaw, speed, phase, scale; Color body, tail; };

static void UpdateFish(Fish &f, float dt, float t) {
    bool nearWall = fabsf(f.pos.x) > TW / 2 - 0.7f || fabsf(f.pos.z) > TD / 2 - 0.6f;
    if (nearWall) {
        float diff = atan2f(-f.pos.z, -f.pos.x) - f.yaw;
        while (diff > PI) diff -= 2 * PI;
        while (diff < -PI) diff += 2 * PI;
        f.yaw += Clamp(diff, -1.0f, 1.0f) * 2.5f * dt;
    } else {
        f.yaw += sinf(t * 0.5f + f.phase) * 0.6f * dt;
    }
    f.pos.x += cosf(f.yaw) * f.speed * dt;
    f.pos.z += sinf(f.yaw) * f.speed * dt;
    f.pos.y += sinf(t * 0.7f + f.phase) * 0.2f * dt;
    f.pos.y = Clamp(f.pos.y, FLOOR_Y + 0.5f, WATER_Y - 0.4f);
}

static void DrawFish(const Fish &f, float t) {
    float s = f.scale;
    rlPushMatrix();
    rlTranslatef(f.pos.x, f.pos.y, f.pos.z);
    rlRotatef(-f.yaw * RAD2DEG, 0, 1, 0);
    rlPushMatrix();
    rlScalef(1.0f, 0.6f, 0.35f);
    DrawSphereEx({0, 0, 0}, 0.3f * s, 12, 12, f.body);
    rlPopMatrix();
    float wag = sinf(t * 8.0f + f.phase) * 0.06f * s;
    DrawCylinderEx({-0.25f * s, 0, 0}, {-0.5f * s, 0, wag}, 0.02f * s, 0.13f * s, 6, f.tail);
    DrawSphereEx({0.2f * s, 0.05f * s, 0.1f * s}, 0.03f * s, 6, 6, BLACK);
    DrawSphereEx({0.2f * s, 0.05f * s, -0.1f * s}, 0.03f * s, 6, 6, BLACK);
    rlPopMatrix();
}

// ------------------------------------------------------------------ bubbles
struct Bubble { Vector3 p; float r, v; };
static const Vector3 AIR_STONE = {2.4f, FLOOR_Y, -1.0f};

static void RespawnBubble(Bubble &b, bool anyHeight) {
    b.p = {AIR_STONE.x + RF(-0.06f, 0.06f), anyHeight ? RF(FLOOR_Y, WATER_Y) : FLOOR_Y + 0.1f,
           AIR_STONE.z + RF(-0.06f, 0.06f)};
    b.r = RF(0.025f, 0.06f);
    b.v = RF(0.5f, 1.0f);
}

// --------------------------------------------------------------------- main
int main() {
    SetConfigFlags(FLAG_MSAA_4X_HINT | FLAG_WINDOW_RESIZABLE);
    InitWindow(1100, 750, "Fish Tank + Ragdoll");
    SetTargetFPS(60);

    Camera3D cam{};
    cam.target = {0, TH * 0.45f, 0};
    cam.up = {0, 1, 0};
    cam.fovy = 45;
    cam.projection = CAMERA_PERSPECTIVE;
    float yaw = 0.5f, pitch = 0.25f, dist = 11.0f;

    Ragdoll doll;

    std::vector<Fish> fish;
    Color cols[] = {ORANGE, GOLD, SKYBLUE, {230, 90, 90, 255}, {150, 120, 230, 255}};
    for (int i = 0; i < 5; i++) {
        fish.push_back({{RF(-2, 2), RF(1.0f, 3.0f), RF(-1, 1)}, RF(0, 2 * PI), RF(0.5f, 0.9f),
                        RF(0, 6), RF(0.7f, 1.2f), cols[i], Fade(cols[i], 0.8f)});
    }

    std::vector<Bubble> bubbles(40);
    for (auto &b : bubbles) RespawnBubble(b, true);

    float acc = 0, time = 0;
    const float DT = 1.0f / 120.0f;

    while (!WindowShouldClose()) {
        float ft = fminf(GetFrameTime(), 0.05f);
        time += ft;
        acc += ft;

        // ---- camera
        if (IsMouseButtonDown(MOUSE_BUTTON_LEFT)) {
            Vector2 d = GetMouseDelta();
            yaw -= d.x * 0.005f;
            pitch = Clamp(pitch + d.y * 0.005f, 0.0f, 1.4f);
        }
        dist = Clamp(dist - GetMouseWheelMove() * 0.6f, 5.0f, 20.0f);
        cam.position = {cam.target.x + dist * cosf(pitch) * sinf(yaw),
                        cam.target.y + dist * sinf(pitch),
                        cam.target.z + dist * cosf(pitch) * cosf(yaw)};

        // ---- input
        if (IsKeyPressed(KEY_R)) doll.Reset();
        if (IsKeyPressed(KEY_SPACE)) doll.Flail();

        Ray ray = GetScreenToWorldRay(GetMousePosition(), cam);
        if (IsMouseButtonPressed(MOUSE_BUTTON_RIGHT)) {
            float best = 1e9f;
            int bi = -1;
            for (int i = 0; i < NP; i++) {
                RayCollision rc = GetRayCollisionSphere(ray, doll.p[i].pos, fmaxf(doll.p[i].radius, 0.12f));
                if (rc.hit && rc.distance < best) { best = rc.distance; bi = i; }
            }
            if (bi >= 0) {
                doll.grabbed = bi;
                doll.grabDist = Vector3Distance(ray.position, doll.p[bi].pos);
            }
        }
        if (IsMouseButtonReleased(MOUSE_BUTTON_RIGHT)) doll.grabbed = -1;
        if (doll.grabbed >= 0)
            doll.grabTarget = Vector3Add(ray.position, Vector3Scale(ray.direction, doll.grabDist));

        // ---- simulation
        while (acc >= DT) { doll.Step(DT, time); acc -= DT; }
        for (auto &f : fish) UpdateFish(f, ft, time);
        for (auto &b : bubbles) {
            b.p.y += b.v * ft;
            b.p.x += sinf(time * 3.0f + b.v * 10.0f) * 0.002f;
            if (b.p.y > WATER_Y - b.r) RespawnBubble(b, false);
        }

        // ---- draw
        BeginDrawing();
        ClearBackground({25, 30, 40, 255});
        BeginMode3D(cam);

        // table + stand
        DrawPlane({0, -0.6f, 0}, {40, 40}, {45, 50, 60, 255});
        DrawCube({0, -0.3f, 0}, TW + 0.5f, 0.6f, TD + 0.5f, {60, 40, 30, 255});

        // sand, rocks, air stone, kelp
        DrawCube({0, FLOOR_Y / 2, 0}, TW - 2 * GLASS, FLOOR_Y, TD - 2 * GLASS, {214, 190, 140, 255});
        for (const Rock &r : ROCKS) DrawSphereEx(r.c, r.r, 12, 12, {110, 110, 115, 255});
        DrawCube(AIR_STONE, 0.18f, 0.1f, 0.18f, GRAY);
        float kelp[3][2] = {{-2.4f, -1.0f}, {2.3f, 1.0f}, {-0.6f, -1.2f}};
        for (auto &k : kelp) {
            Vector3 prev = {k[0], FLOOR_Y, k[1]};
            for (int i = 1; i <= 7; i++) {
                float sway = sinf(time * 1.3f + k[0] * 2.0f + i * 0.6f) * 0.05f * i;
                Vector3 cur = {k[0] + sway, FLOOR_Y + i * 0.42f, k[1] + sway * 0.5f};
                DrawCylinderEx(prev, cur, 0.045f, 0.04f, 6, {40, 140, 70, 255});
                prev = cur;
            }
        }

        for (const Fish &f : fish) DrawFish(f, time);
        doll.Draw();

        // transparent things last: bubbles, water, glass
        rlDrawRenderBatchActive();
        rlDisableDepthMask();
        for (const Bubble &b : bubbles) DrawSphereEx(b.p, b.r, 6, 6, {255, 255, 255, 110});
        float wh = WATER_Y - FLOOR_Y;
        DrawCube({0, FLOOR_Y + wh / 2, 0}, TW - 2 * GLASS, wh, TD - 2 * GLASS, {40, 120, 200, 55});
        Color glass = {190, 225, 240, 35};
        DrawCube({0, TH / 2, TD / 2 - GLASS / 2}, TW, TH, GLASS, glass);    // front/back
        DrawCube({0, TH / 2, -TD / 2 + GLASS / 2}, TW, TH, GLASS, glass);
        DrawCube({TW / 2 - GLASS / 2, TH / 2, 0}, GLASS, TH, TD, glass);    // sides
        DrawCube({-TW / 2 + GLASS / 2, TH / 2, 0}, GLASS, TH, TD, glass);
        rlDrawRenderBatchActive();
        rlEnableDepthMask();

        DrawCubeWires({0, TH / 2, 0}, TW, TH, TD, {20, 20, 25, 255});
        EndMode3D();

        DrawText("Left-drag: orbit   Wheel: zoom   Right-drag: grab body part   SPACE: flail   R: reset",
                 12, 10, 18, RAYWHITE);
        DrawFPS(12, 36);
        EndDrawing();
    }
    CloseWindow();
    return 0;
}
