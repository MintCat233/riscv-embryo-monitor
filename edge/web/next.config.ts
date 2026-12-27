import type { NextConfig } from "next";

const isDev = process.env.NODE_ENV === "development";
const apiOrigin = process.env.EDGE_API_ORIGIN || "http://127.0.0.1:8766";

const nextConfig: NextConfig = {
  ...(isDev
    ? {
        async rewrites() {
          return [
            {
              source: "/api/:path*",
              destination: `${apiOrigin}/api/:path*`,
            },
          ];
        },
      }
    : {
        output: "export",
      }),
  images: {
    unoptimized: true,
  },
  trailingSlash: false,
};

export default nextConfig;
