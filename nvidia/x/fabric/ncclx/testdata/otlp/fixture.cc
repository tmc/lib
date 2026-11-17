// fixture.cc drives the unmodified NCCL Inspector OTLP exporter
// (plugins/profiler/inspector/inspector_otel.cc) end to end and records the
// HTTP request it sends. See ../README.md for the build command.
//
// Usage: fixture verbose|aggregated OUT
//
// It writes OUT.json (the request body) and OUT.headers (request line and
// headers). Only the hostname, the clock and the logger are stubbed; the
// comm list, completed rings, aggregation, JSON encoding and HTTP framing are
// the exporter's own.

#include <arpa/inet.h>
#include <netinet/in.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#include <string>

static int fixtureGethostname(char* name, size_t len) {
  snprintf(name, len, "fixture-node");
  return 0;
}
#define gethostname fixtureGethostname
#include "inspector_otel.cc"
#undef gethostname

static void fixtureLog(ncclDebugLogLevel, unsigned long, const char*, int,
                       const char* fmt, ...) {
  (void)fmt;
}
ncclDebugLogger_t logFn = fixtureLog;

// The dump time; per-operation points carry their own timestamps.
uint64_t inspectorGetTime() { return 1762400000000000ULL; }

const char* ncclFuncToString(ncclFunc_t fn) {
  switch (fn) {
  case ncclFuncAllGather: return "AllGather";
  case ncclFuncAllReduce: return "AllReduce";
  case ncclFuncBroadcast: return "Broadcast";
  case ncclFuncRecv: return "Recv";
  case ncclFuncReduce: return "Reduce";
  case ncclFuncReduceScatter: return "ReduceScatter";
  case ncclFuncSendRecv: return "SendRecv";
  case ncclFuncSend: return "Send";
  case ncclFuncAll2All: return "All2All";
  case ncclFuncAllGatherV: return "AllGatherV";
  default: return "Invalid";
  }
}

const char* inspectorErrorString(inspectorResult_t) { return "error"; }
inspectorResult_t inspectorLockRd(pthread_rwlock_t* l) {
  return pthread_rwlock_rdlock(l) ? inspectorLockError : inspectorSuccess;
}
inspectorResult_t inspectorLockWr(pthread_rwlock_t* l) {
  return pthread_rwlock_wrlock(l) ? inspectorLockError : inspectorSuccess;
}
inspectorResult_t inspectorUnlockRWLock(pthread_rwlock_t* l) {
  return pthread_rwlock_unlock(l) ? inspectorLockError : inspectorSuccess;
}

struct capture {
  int fd;
  std::string request;
};

static void* serve(void* arg) {
  capture* c = (capture*)arg;
  int conn = accept(c->fd, nullptr, nullptr);
  if (conn < 0) return nullptr;
  char buf[4096];
  size_t want = std::string::npos;
  for (;;) {
    ssize_t n = recv(conn, buf, sizeof buf, 0);
    if (n <= 0) break;
    c->request.append(buf, n);
    size_t end = c->request.find("\r\n\r\n");
    if (end != std::string::npos && want == std::string::npos) {
      size_t cl = c->request.find("Content-Length: ");
      if (cl == std::string::npos || cl > end) break;
      want = end + 4 + strtoul(c->request.c_str() + cl + 16, nullptr, 10);
    }
    if (want != std::string::npos && c->request.size() >= want) break;
  }
  const char* resp = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}";
  send(conn, resp, strlen(resp), 0);
  close(conn);
  return nullptr;
}

static inspectorCommInfo* newComm(int rank, int device) {
  inspectorCommInfo* c = (inspectorCommInfo*)calloc(1, sizeof(*c));
  // Tabs and quotes exercise the exporter's JSON string escaping.
  snprintf(c->commNameStr, sizeof c->commNameStr, "DP \"0\"\tfixture");
  c->commName = c->commNameStr;
  c->commHash = 0x1234abcd5678ef90ULL;
  // The pinned producer formats into a 17-byte buffer (see ../README.md).
  snprintf(c->commHashStr, NCCL_COMM_HASH_LENGTH, "0x%lx",
           (unsigned long)c->commHash);
  c->rank = rank;
  c->nranks = 2;
  c->nnodes = 1;
  c->cudaDeviceId = device;
  snprintf(c->deviceUuidStr, sizeof c->deviceUuidStr,
           "00000000-0000-0000-0000-00000000000%d", device);
  pthread_rwlock_init(&c->guard, nullptr);
  inspectorRingInit(&c->completedCollRing, 16, sizeof(inspectorCompletedOpInfo));
  inspectorRingInit(&c->completedP2pRing, 16, sizeof(inspectorCompletedOpInfo));
  return c;
}

static void addColl(inspectorCommInfo* c, uint64_t sn, size_t bytes,
                    uint64_t us, double algo, double bus, uint64_t ts) {
  inspectorCompletedOpInfo op;
  memset(&op, 0, sizeof op);
  op.func = ncclFuncAllReduce;
  op.sn = sn;
  op.timestampUsec = ts;
  op.msgSizeBytes = bytes;
  op.execTimeUsecs = us;
  op.algoBwGbs = algo;
  op.busBwGbs = bus;
  op.algo = "RING";
  op.proto = "LL128";
  inspectorRingEnqueue(&c->completedCollRing, &op);
  c->dump_coll = true;
}

static void addP2p(inspectorCommInfo* c, ncclFunc_t fn, uint64_t sn, int peer,
                   size_t bytes, uint64_t us, double bw, uint64_t ts) {
  inspectorCompletedOpInfo op;
  memset(&op, 0, sizeof op);
  op.isP2p = true;
  op.func = fn;
  op.sn = sn;
  op.peer = peer;
  op.timestampUsec = ts;
  op.msgSizeBytes = bytes;
  op.execTimeUsecs = us;
  op.algoBwGbs = bw;
  op.busBwGbs = bw;
  inspectorRingEnqueue(&c->completedP2pRing, &op);
  c->dump_p2p = true;
}

int main(int argc, char** argv) {
  if (argc != 3) {
    fprintf(stderr, "usage: fixture verbose|aggregated OUT\n");
    return 2;
  }
  bool verbose = strcmp(argv[1], "verbose") == 0;

  capture c;
  c.fd = socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in addr;
  memset(&addr, 0, sizeof addr);
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  socklen_t len = sizeof addr;
  if (bind(c.fd, (sockaddr*)&addr, sizeof addr) || listen(c.fd, 1)
      || getsockname(c.fd, (sockaddr*)&addr, &len)) {
    perror("listen");
    return 1;
  }
  char endpoint[64];
  // No path: the exporter appends /v1/metrics.
  snprintf(endpoint, sizeof endpoint, "http://127.0.0.1:%d", ntohs(addr.sin_port));
  setenv("NCCL_INSPECTOR_OTEL_EXPORT", "1", 1);
  setenv("NCCL_INSPECTOR_OTEL_VERBOSE", verbose ? "1" : "0", 1);
  setenv("OTEL_EXPORTER_OTLP_METRICS_ENDPOINT", endpoint, 1);
  setenv("OTEL_RESOURCE_ATTRIBUTES", "cluster=fixture,team=lib", 1);
  unsetenv("OTEL_SERVICE_NAME");
  unsetenv("SLURM_JOB_ID");
  inspectorOtelInitFromEnv();
  if (!inspectorOtelIsEnabled()) {
    fprintf(stderr, "exporter disabled\n");
    return 1;
  }

  inspectorCommInfo* r0 = newComm(0, 0);
  inspectorCommInfo* r1 = newComm(1, 1);
  r0->next = r1;
  const uint64_t t = 1762399999000000ULL;
  for (int i = 0; i < 3; i++) {
    addColl(r0, i + 1, 1048576, 100 + i, 10.5 + i, 10.5 + i, t + 10 * i);
    addColl(r1, i + 1, 1048576, 110 + i, 9.25 + i, 9.25 + i, t + 10 * i + 1);
  }
  addP2p(r0, ncclFuncSend, 1, 1, 65536, 40, 1.625, t + 100);
  addP2p(r1, ncclFuncRecv, 1, 0, 65536, 41, 1.5, t + 101);

  inspectorCommInfoList list;
  list.comms = r0;
  list.ncomms = 2;
  pthread_rwlock_init(&list.guard, nullptr);

  pthread_t th;
  pthread_create(&th, nullptr, serve, &c);
  inspectorOtelCommInfoListDump(&list);
  pthread_join(th, nullptr);

  size_t end = c.request.find("\r\n\r\n");
  if (end == std::string::npos) {
    fprintf(stderr, "no request captured\n");
    return 1;
  }
  std::string out = argv[2];
  FILE* f = fopen((out + ".headers").c_str(), "w");
  // The Host header names an ephemeral port; replace it so output is stable.
  std::string head = c.request.substr(0, end + 2);
  size_t host = head.find("Host: 127.0.0.1:");
  if (host != std::string::npos) {
    size_t eol = head.find("\r\n", host);
    head.replace(host, eol - host, "Host: 127.0.0.1:PORT");
  }
  fwrite(head.data(), 1, head.size(), f);
  fclose(f);
  f = fopen((out + ".json").c_str(), "w");
  fwrite(c.request.data() + end + 4, 1, c.request.size() - end - 4, f);
  fclose(f);
  return 0;
}
