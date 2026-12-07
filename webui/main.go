// Command webui is the fastasfuck web UI: engine profiles, and the engine container through the Podman API.
package main

import (
	"context"
	"errors"
	"flag"
	"log"
	"net"
	"net/http"
	"os"
	"os/signal"
	"strconv"
	"syscall"
	"time"
)

func main() {
	socket := flag.String("socket", "/run/podman.sock", "Podman API unix socket")
	container := flag.String("engine-container", "fastasfuck", "name of the engine container")
	profiles := flag.String("profiles", "/profiles", "directory of engine .conf files")
	checker := flag.String("checker", "/app/cfgcheck", "binary built from cfgcheck.cpp")
	static := flag.String("static", "/app/static", "the built frontend")
	docs := flag.String("docs", "/app/CONFIGURATION.md", "option groups come from its section 2")
	seed := flag.String("seed", "/app/deploy", "configs copied into an empty profiles directory")
	host := flag.String("host", "0.0.0.0", "address to listen on")
	port := flag.Int("port", 5380, "port to listen on")
	flag.Parse()
	log.SetPrefix("[webui] ")
	if flag.NArg() > 0 {
		log.Fatalf("unexpected argument %q", flag.Arg(0))
	}

	a, err := newApp(*profiles, *checker, *docs, *static, *seed, newPodman(*socket, *container))
	if err != nil {
		log.Fatal(err)
	}
	address := net.JoinHostPort(*host, strconv.Itoa(*port))
	listener, err := net.Listen("tcp", address)
	if err != nil {
		log.Fatal(err)
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM, syscall.SIGHUP)
	server := &http.Server{Handler: a, ReadHeaderTimeout: 10 * time.Second, ReadTimeout: time.Minute,
		IdleTimeout: 2 * time.Minute}
	go func() {
		if err := server.Serve(listener); !errors.Is(err, http.ErrServerClosed) {
			log.Fatal(err)
		}
	}()
	go a.sampleMetrics(ctx)
	log.Printf("listening on http://%s/ (no password); profiles in %s", address, a.dir)
	if !a.checkerOK() {
		log.Printf("config checker not found: %s", a.checker)
	}

	<-ctx.Done()
	stop() // a second signal kills
	timeout, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	server.Shutdown(timeout)
	a.actions.Wait() // finish a switch in flight, if we are given the time
}
