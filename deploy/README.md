# Putting it online: the page on a small server, the model on your own machine

On one machine, `bash scripts/serve.sh` is all you need. This folder is for the other case: a public page
that is always there, on a small server without a graphics card, while the model runs on a machine of
yours, only when you want it. This is how we have run it.

```
a visitor --> Cloudflare --> tunnel --> THE FRONT, on the server: the page, the cutting, the joining
                                            |
                                            |  the front's service token, and a key
                                            v
              Cloudflare Access --> tunnel --> THE READER, on your machine: the model
```

- **No port is opened anywhere.** Each side holds a tunnel that it opens itself, towards Cloudflare.
- **Two locks on your machine**: Cloudflare Access lets only the front's service token through, and the
  reader also asks for its own key.
- **Your machine never opens a visitor's file**: the front draws each picture again, and the reader sees
  only that. The reader has no way out to the internet or to your home network, no Linux privileges, a
  read-only system, and sees nothing but its code and the model.
- **When the model is offline**, the page still cuts a recording into its screens and shows the examples'
  recorded readings, and says that the model runs on demand.
- **A reading is a job**: the page sends the file once, then asks how it is going every two seconds.
  Cloudflare ends a request after 100 seconds, and a recording read on a processor takes minutes.
- **Limits**: files up to 50 MB, one recording cut at a time, six readings at once on the page, twelve
  waiting at the reader. The front is held to 1.5 GB of memory.

## The steps

You need a domain on Cloudflare, a server with Docker that you reach by ssh, and the model on your own
machine (`python -m cavescribe.fetch`, in the main README).

1. **Your settings.** Copy the example and fill its first part: your domain, the two names, the server. Git
   ignores the copy: your domain, your server and every key stay in this one file.

   ```bash
   cp deploy/secrets.env.example deploy/secrets.env
   ```

2. **Cloudflare, once.** With an API token of yours (its rights are listed at the top of the script), this
   makes the two tunnels, their names, the service token and the Access rule, and writes the keys into
   the same file.

   ```bash
   export CLOUDFLARE_API_TOKEN=...
   bash scripts/lab.sh --cpu python deploy/cloudflare.py --check
   bash scripts/lab.sh --cpu python deploy/cloudflare.py
   ```

3. **The front's image.** Push a version tag to your own copy of this repository: GitHub builds the image
   (`.github/workflows/front-image.yml`) into `ghcr.io/<your account>/cavescribe-front`. Put that name in
   `FRONT_IMAGE` and the tag in `CAVESCRIBE_VERSION`. If the image is private, sign the server in to
   `ghcr.io` once with `docker login`.

   ```bash
   git tag v0.1.0 && git push origin v0.1.0
   ```

4. **The server.** This sends the compose file and its values, pulls the image and starts the front and
   its tunnel. `--down` stops them.

   ```bash
   bash deploy/ship.sh
   ```

5. **The model online, when you want it**, from your machine:

   ```bash
   bash scripts/serve.sh --public          # on the processor; --gpu for the graphics card
   bash scripts/serve.sh --stop            # offline again: nothing reaches your machine
   ```

For a new version: a new tag, `CAVESCRIBE_VERSION` changed, then `bash deploy/ship.sh` again.
