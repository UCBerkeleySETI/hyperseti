document.addEventListener("DOMContentLoaded", function () {
  if (typeof mermaid !== "undefined") {
    mermaid.initialize({
      startOnLoad: true,
      theme: "base",
      themeVariables: {
        primaryColor: "#fdf6ec",
        primaryTextColor: "#332e31",
        primaryBorderColor: "#a55a27",
        lineColor: "#70605c",
        secondaryColor: "#f5ebe0",
        tertiaryColor: "#fffaf5",
        clusterBkg: "#faf6f2",
        clusterBorder: "#a3948f",
        fontFamily: "inherit"
      }
    });
  }
});
