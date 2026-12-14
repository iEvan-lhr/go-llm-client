package turn

import (
	"bufio"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strings"
)

var ErrDone = errors.New("SSE completed")

func ScanSSE(resp *http.Response, handleData func(string) error) error {
	scanner := bufio.NewScanner(resp.Body)
	// Image/audio/tool events can contain large base64 payloads. Keep the
	// initial allocation small while allowing a complete multimodal event.
	scanner.Buffer(make([]byte, 64*1024), 64*1024*1024)

	var dataLines []string
	dispatch := func() error {
		if len(dataLines) == 0 {
			return nil
		}
		data := strings.Join(dataLines, "\n")
		dataLines = dataLines[:0]
		return handleData(data)
	}

	for scanner.Scan() {
		line := scanner.Text()
		if line == "" {
			if err := dispatch(); err != nil {
				if err == ErrDone {
					return nil
				}
				return err
			}
			continue
		}
		if strings.HasPrefix(line, "data:") {
			// Some compatible endpoints omit the blank line between complete
			// JSON events. Keep genuine multiline payloads intact.
			if len(dataLines) == 1 && json.Valid([]byte(dataLines[0])) {
				if err := dispatch(); err != nil {
					if err == ErrDone {
						return nil
					}
					return err
				}
			}
			dataLines = append(dataLines, strings.TrimPrefix(strings.TrimPrefix(line, "data:"), " "))
		}
	}
	if err := scanner.Err(); err != nil {
		return fmt.Errorf("SSE read failed: %w", err)
	}
	err := dispatch()
	if err == ErrDone {
		return nil
	}
	return err
}
